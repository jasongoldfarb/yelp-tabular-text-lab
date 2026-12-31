"""Reproducible --eval-only metrics, calibration, top-10% lift, and paired bootstraps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    roc_auc_score,
)

from yelp_lab.benchmark import MODEL_DISPLAY_NAMES
from yelp_lab.constants import DEFAULT_HOLDOUT_METRO, DEFAULT_PRIMARY_METRO

MODEL_ORDER: tuple[str, ...] = ("m0", "m1", "m1_plus", "m2a", "m2b", "m3", "m3_plus")
DEFAULT_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("m1_plus", "m1"),
    ("m2a", "m1"),
    ("m2b", "m1"),
    ("m3", "m1"),
    ("m3_plus", "m1"),
    ("m3", "m2a"),
)
PART3_BOOTSTRAP_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("m2a", "m1"),
    ("m3", "m1"),
    ("m3_plus", "m1"),
    ("m3", "m2a"),
)
PART3_TRIAGE_FRACS: tuple[float, ...] = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 1.00)


def _round_or_none(val: float, digits: int) -> float | None:
    """Round finite floats to ``digits`` decimal places; map NaN/inf to ``None``."""
    return round(float(val), digits) if np.isfinite(val) else None


def _build_part3_split_labels(pred_dir: Path) -> dict[str, str]:
    """Derive human-readable Part 3 split labels from ``runtime_and_manifest.json`` when present."""
    manifest_path = pred_dir / "runtime_and_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    raw_primary = str(manifest.get("primary_metro") or DEFAULT_PRIMARY_METRO)
    raw_holdout = str(manifest.get("holdout_metro") or DEFAULT_HOLDOUT_METRO)
    primary_city = raw_primary.split(",", 1)[0].strip() or DEFAULT_PRIMARY_METRO
    holdout_city = raw_holdout.split(",", 1)[0].strip() or DEFAULT_HOLDOUT_METRO
    primary_short = "Philly" if primary_city == "Philadelphia" else primary_city
    return {
        "test_a": f"{primary_short} 2019 (Test A)",
        "test_b": f"{primary_short} 2020-21 COVID (Test B)",
        "test_c": f"{holdout_city} 2019 Holdout (Test C)",
    }


def _score_binary_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    base_rate: float,
) -> dict[str, float]:
    flagged = y_prob >= threshold
    n_flag = int(flagged.sum())
    n_pos = int(y_true.sum())
    tp = int((flagged & (y_true == 1)).sum())
    flagged_rate = n_flag / len(y_true) if len(y_true) > 0 else 0.0
    precision = tp / n_flag if n_flag > 0 else 0.0
    recall = tp / n_pos if n_pos > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    lift = (precision / base_rate) if base_rate > 0.0 else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "flagged_rate": round(flagged_rate, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "lift": round(lift, 4),
    }


def _compute_threshold_operating_points(
    *,
    val_df: pl.DataFrame | None,
    test_a_df: pl.DataFrame,
) -> pl.DataFrame:
    """Compute Top-10% triage, Val-tuned max-F1, and default 0.50 operating points on Test A."""
    y_a = test_a_df["target_neg"].to_numpy().astype(np.int8)
    n_a = len(y_a)
    n_pos = int(y_a.sum())
    base_rate = float(y_a.mean()) if n_a > 0 else 0.0
    k10 = max(1, round(0.10 * n_a)) if n_a > 0 else 0

    y_val = val_df["target_neg"].to_numpy().astype(np.int8) if val_df is not None else None
    val_has_both_classes = y_val is not None and 0 < int(y_val.sum()) < len(y_val)

    rows: list[dict[str, Any]] = []
    for model_key in MODEL_ORDER:
        col = f"prob_{model_key}"
        if col not in test_a_df.columns:
            continue
        p_a = test_a_df[col].to_numpy().astype(np.float64)
        model_label = MODEL_DISPLAY_NAMES.get(model_key, model_key)

        # 1. Top-10% capacity triage (tie-invariant precision & lift)
        top10_prec, top10_lift = compute_top_k_precision_lift(y_a, p_a, frac=0.10)
        top10_thr = float(np.partition(p_a, n_a - k10)[n_a - k10]) if n_a > 0 else 0.5
        top10_rec = (top10_prec * k10 / n_pos) if n_pos > 0 else 0.0
        top10_f1 = (
            (2.0 * top10_prec * top10_rec / (top10_prec + top10_rec))
            if (top10_prec + top10_rec) > 0.0
            else 0.0
        )
        rows.append(
            {
                "split": "test_a",
                "model": model_key,
                "model_label": model_label,
                "operating_point": "top10_triage",
                "threshold": round(top10_thr, 4),
                "flagged_rate": round(k10 / n_a, 4) if n_a > 0 else 0.0,
                "precision": round(top10_prec, 4),
                "recall": round(top10_rec, 4),
                "f1": round(top10_f1, 4),
                "lift": round(top10_lift, 4),
            }
        )

        # 2. Val-tuned max-F1 threshold frozen on Val, evaluated on Test A
        if val_df is not None and col in val_df.columns:
            if val_has_both_classes and y_val is not None:
                p_val = val_df[col].to_numpy().astype(np.float64)
                prec_v, rec_v, thr_v = precision_recall_curve(y_val, p_val)
                denom = prec_v[:-1] + rec_v[:-1]
                f1_v = np.divide(
                    2.0 * prec_v[:-1] * rec_v[:-1],
                    denom,
                    out=np.zeros_like(denom, dtype=np.float64),
                    where=denom > 0.0,
                )
                best_thr = float(thr_v[int(np.argmax(f1_v))]) if len(thr_v) > 0 else 0.5
            else:
                best_thr = 0.5
            rows.append(
                {
                    "split": "test_a",
                    "model": model_key,
                    "model_label": model_label,
                    "operating_point": "val_max_f1",
                    **_score_binary_threshold(y_a, p_a, best_thr, base_rate),
                }
            )

        # 3. Default 0.50 cutoff
        rows.append(
            {
                "split": "test_a",
                "model": model_key,
                "model_label": model_label,
                "operating_point": "default_050",
                **_score_binary_threshold(y_a, p_a, 0.5, base_rate),
            }
        )

    return pl.DataFrame(rows)


def compute_ece(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[float, pl.DataFrame]:
    """Compute equal-width Expected Calibration Error and per-bin calibration table."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_t)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    ece = 0.0
    rows: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (y_p >= lo) & (y_p <= hi if i == n_bins - 1 else y_p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append(
                {
                    "bin": i + 1,
                    "bin_lo": round(lo, 2),
                    "bin_hi": round(hi, 2),
                    "n": 0,
                    "mean_pred": None,
                    "mean_true": None,
                    "abs_gap": None,
                }
            )
            continue
        mean_pred = float(y_p[mask].mean())
        mean_true = float(y_t[mask].mean())
        gap = abs(mean_pred - mean_true)
        ece += (cnt / n) * gap
        rows.append(
            {
                "bin": i + 1,
                "bin_lo": round(lo, 2),
                "bin_hi": round(hi, 2),
                "n": cnt,
                "mean_pred": round(mean_pred, 5),
                "mean_true": round(mean_true, 5),
                "abs_gap": round(gap, 5),
            }
        )
    return float(ece), pl.DataFrame(rows)


def compute_top_k_precision_lift(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    frac: float = 0.10,
) -> tuple[float, float]:
    """Compute Top-k precision and lift with deterministic exact-tie averaging."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    n = len(y_t)
    if n == 0:
        return 0.0, 0.0
    k = max(1, round(n * frac))
    base_rate = float(y_t.mean())

    # Threshold at k-th largest value (order-invariant)
    part = np.partition(y_p, n - k)
    threshold = float(part[n - k])

    above_mask = y_p > threshold
    tied_mask = y_p == threshold
    n_above = int(above_mask.sum())
    pos_above = float(y_t[above_mask].sum())

    rem = k - n_above
    n_tied = int(tied_mask.sum())
    pos_tied = float(y_t[tied_mask].sum())
    expected_pos = pos_above + (rem * (pos_tied / n_tied) if n_tied > 0 and rem > 0 else 0.0)

    precision = expected_pos / k
    lift = (precision / base_rate) if base_rate > 0.0 else 0.0
    return float(precision), float(lift)


def _fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_pos = float(y_true.sum())
    n_neg = float(len(y_true) - n_pos)
    if n_pos == 0.0 or n_neg == 0.0:
        return float("nan")
    ranks = rankdata(y_score, method="average")
    sum_pos_ranks = float(ranks[y_true == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def _compute_metrics_tuple(
    y_true: np.ndarray, y_prob: np.ndarray
) -> tuple[float, float, float, float]:
    """Return ``(roc_auc, pr_auc, brier, top10_lift)`` for one bootstrap sample."""
    roc = _fast_roc_auc(y_true, y_prob)
    pr = (
        float(average_precision_score(y_true, y_prob))
        if 0 < y_true.sum() < len(y_true)
        else float("nan")
    )
    brier = float(np.mean((y_prob - y_true) ** 2))
    _, lift = compute_top_k_precision_lift(y_true, y_prob, frac=0.10)
    return (roc, pr, brier, lift)


def _row_bootstrap_chunk(
    y_true: np.ndarray,
    prob_cand: np.ndarray,
    prob_ref: np.ndarray,
    n_draws: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    out = np.empty((n_draws, 4), dtype=np.float64)
    for i in range(n_draws):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ca = _compute_metrics_tuple(yt, prob_cand[idx])
        re = _compute_metrics_tuple(yt, prob_ref[idx])
        out[i, 0] = ca[0] - re[0]
        out[i, 1] = ca[1] - re[1]
        out[i, 2] = ca[2] - re[2]
        out[i, 3] = ca[3] - re[3]
    return out


def _cluster_bootstrap_chunk(
    y_true: np.ndarray,
    prob_cand: np.ndarray,
    prob_ref: np.ndarray,
    cluster_rows: list[np.ndarray],
    n_draws: int,
    seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_clusters = len(cluster_rows)
    out = np.empty((n_draws, 4), dtype=np.float64)
    for i in range(n_draws):
        chosen = rng.integers(0, n_clusters, size=n_clusters)
        idx = np.concatenate([cluster_rows[c] for c in chosen])
        yt = y_true[idx]
        ca = _compute_metrics_tuple(yt, prob_cand[idx])
        re = _compute_metrics_tuple(yt, prob_ref[idx])
        out[i, 0] = ca[0] - re[0]
        out[i, 1] = ca[1] - re[1]
        out[i, 2] = ca[2] - re[2]
        out[i, 3] = ca[3] - re[3]
    return out


def run_paired_bootstrap(
    *,
    y_true: np.ndarray,
    prob_cand: np.ndarray,
    prob_ref: np.ndarray,
    business_ids: np.ndarray,
    n_draws: int = 5000,
    seed: int = 42,
    n_jobs: int = -1,
) -> list[dict[str, Any]]:
    """Run row-level and business-clustered paired bootstraps returning 95% CIs."""
    y_t = np.asarray(y_true, dtype=np.int8)
    p_c = np.asarray(prob_cand, dtype=np.float64)
    p_r = np.asarray(prob_ref, dtype=np.float64)

    obs_c = _compute_metrics_tuple(y_t, p_c)
    obs_r = _compute_metrics_tuple(y_t, p_r)
    metric_names = ("delta_roc_auc", "delta_pr_auc", "delta_brier", "delta_top10_lift")
    observed = [obs_c[i] - obs_r[i] for i in range(4)]

    # Split draws across worker chunks for fast 5,000-draw execution
    n_chunks = 8 if n_draws >= 400 else 1
    chunk_sizes = [n_draws // n_chunks] * n_chunks
    for i in range(n_draws % n_chunks):
        chunk_sizes[i] += 1

    ss = np.random.SeedSequence(seed)
    row_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(n_chunks)]
    clu_seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(n_chunks)]

    if n_chunks == 1:
        row_draws = _row_bootstrap_chunk(y_t, p_c, p_r, chunk_sizes[0], row_seeds[0])
    else:
        parts = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_row_bootstrap_chunk)(y_t, p_c, p_r, sz, sd)
            for sz, sd in zip(chunk_sizes, row_seeds, strict=True)
        )
        row_draws = np.vstack(parts)

    # Pre-group row indices by business_id for cluster resampling
    order = np.argsort(business_ids, kind="mergesort")
    sorted_biz = business_ids[order]
    split_pts = np.flatnonzero(sorted_biz[1:] != sorted_biz[:-1]) + 1
    cluster_rows = np.split(order, split_pts)

    if n_chunks == 1:
        clu_draws = _cluster_bootstrap_chunk(
            y_t, p_c, p_r, cluster_rows, chunk_sizes[0], clu_seeds[0]
        )
    else:
        parts_c = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_cluster_bootstrap_chunk)(y_t, p_c, p_r, cluster_rows, sz, sd)
            for sz, sd in zip(chunk_sizes, clu_seeds, strict=True)
        )
        clu_draws = np.vstack(parts_c)

    results: list[dict[str, Any]] = []
    for scheme_name, draws in (("row_paired", row_draws), ("business_clustered", clu_draws)):
        for m_idx, m_name in enumerate(metric_names):
            vals = draws[:, m_idx]
            finite = vals[np.isfinite(vals)]
            if len(finite) == 0:
                lo, hi, p_zero = float("nan"), float("nan"), float("nan")
            else:
                lo = float(np.percentile(finite, 2.5))
                hi = float(np.percentile(finite, 97.5))
                # Two-sided proportion crossing zero
                p_zero = float(2.0 * min(np.mean(finite <= 0.0), np.mean(finite >= 0.0)))
                p_zero = min(p_zero, 1.0)
            results.append(
                {
                    "bootstrap_type": scheme_name,
                    "metric": m_name,
                    "n_draws": n_draws,
                    "delta_point": _round_or_none(observed[m_idx], 6),
                    "ci95_low": _round_or_none(lo, 6),
                    "ci95_high": _round_or_none(hi, 6),
                    "p_two_sided": _round_or_none(p_zero, 5),
                }
            )
    return results


def evaluate_part2(
    *,
    pred_dir: Path,
    out_dir: Path,
    n_bootstraps: int = 5000,
    seed: int = 42,
) -> dict[str, Path]:
    """Run reproducible --eval-only Part 2 metrics, calibration, and paired bootstraps."""
    manifest_path = pred_dir / "runtime_and_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    timings = manifest.get("timings_seconds", {})

    metric_rows: list[dict[str, Any]] = []
    calib_frames: list[pl.DataFrame] = []
    val_df: pl.DataFrame | None = None
    test_a_df: pl.DataFrame | None = None

    for split_name in ("val", "test_a"):
        pred_path = pred_dir / f"{split_name}_predictions.parquet"
        if not pred_path.exists():
            continue
        df = pl.read_parquet(pred_path)
        if split_name == "val":
            val_df = df
        elif split_name == "test_a":
            test_a_df = df

        y_true = df["target_neg"].to_numpy().astype(np.int8)
        base_rate = float(y_true.mean())

        for model_key in MODEL_ORDER:
            col = f"prob_{model_key}"
            if col not in df.columns:
                continue
            y_prob = df[col].to_numpy().astype(np.float64)
            roc = (
                float(roc_auc_score(y_true, y_prob))
                if 0 < y_true.sum() < len(y_true)
                else float("nan")
            )
            pr = (
                float(average_precision_score(y_true, y_prob))
                if 0 < y_true.sum() < len(y_true)
                else float("nan")
            )
            brier = float(brier_score_loss(y_true, y_prob))
            ece, cal_df = compute_ece(y_true, y_prob, n_bins=10)
            top10_prec, top10_lift = compute_top_k_precision_lift(y_true, y_prob, frac=0.10)
            t_info = timings.get(model_key, {})

            metric_rows.append(
                {
                    "split": split_name,
                    "model": model_key,
                    "model_label": MODEL_DISPLAY_NAMES.get(model_key, model_key),
                    "n_rows": df.height,
                    "base_rate": round(base_rate, 5),
                    "roc_auc": _round_or_none(roc, 6),
                    "pr_auc": _round_or_none(pr, 6),
                    "brier": round(brier, 6),
                    "ece_10bin": round(ece, 6),
                    "top10_precision": round(top10_prec, 6),
                    "top10_lift": round(top10_lift, 4),
                    "feature_seconds": float(t_info.get("feature_seconds", 0.0)),
                    "train_seconds": float(t_info.get("train_seconds", 0.0)),
                    "total_seconds": round(
                        float(t_info.get("feature_seconds", 0.0))
                        + float(t_info.get("train_seconds", 0.0)),
                        2,
                    ),
                }
            )
            calib_frames.append(
                cal_df.with_columns(
                    pl.lit(split_name).alias("split"),
                    pl.lit(model_key).alias("model"),
                ).select(
                    [
                        "split",
                        "model",
                        "bin",
                        "bin_lo",
                        "bin_hi",
                        "n",
                        "mean_pred",
                        "mean_true",
                        "abs_gap",
                    ]
                )
            )

    if not metric_rows:
        raise FileNotFoundError(
            f"No Part 2 prediction parquet files found in {pred_dir} "
            "(expected val_predictions.parquet and/or test_a_predictions.parquet)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    metrics_path = out_dir / "model_metrics_part2.csv"
    pl.DataFrame(metric_rows).write_csv(metrics_path)
    written["model_metrics_part2.csv"] = metrics_path

    if calib_frames:
        cal_path = out_dir / "calibration_curves.csv"
        pl.concat(calib_frames).write_csv(cal_path)
        written["calibration_curves.csv"] = cal_path

    if test_a_df is not None:
        ops_df = _compute_threshold_operating_points(val_df=val_df, test_a_df=test_a_df)
        ops_path = out_dir / "threshold_operating_points.csv"
        ops_df.write_csv(ops_path)
        written["threshold_operating_points.csv"] = ops_path
        print(
            f"Running {n_bootstraps:,} paired & business-clustered bootstraps on Test A...",
            flush=True,
        )
        y_a = test_a_df["target_neg"].to_numpy().astype(np.int8)
        biz_a = test_a_df["business_id"].to_numpy()
        boot_rows: list[dict[str, Any]] = []
        for idx, (cand, ref) in enumerate(DEFAULT_COMPARISONS):
            cand_col, ref_col = f"prob_{cand}", f"prob_{ref}"
            if cand_col not in test_a_df.columns or ref_col not in test_a_df.columns:
                continue
            print(f"  - Comparing {cand} vs {ref}...", flush=True)
            res = run_paired_bootstrap(
                y_true=y_a,
                prob_cand=test_a_df[cand_col].to_numpy(),
                prob_ref=test_a_df[ref_col].to_numpy(),
                business_ids=biz_a,
                n_draws=n_bootstraps,
                seed=seed + idx * 101,
            )
            for r in res:
                boot_rows.append(
                    {
                        "split": "test_a",
                        "candidate": cand,
                        "reference": ref,
                        "comparison": f"{cand} - {ref}",
                        **r,
                    }
                )
        boot_path = out_dir / "paired_bootstrap_deltas.csv"
        pl.DataFrame(boot_rows).write_csv(boot_path)
        written["paired_bootstrap_deltas.csv"] = boot_path

    return written


def evaluate_part3(
    *,
    pred_dir: Path,
    out_dir: Path,
    n_bootstraps: int = 5000,
    seed: int = 42,
) -> dict[str, Path]:
    """Run reproducible --eval-only Part 3 cross-year & cross-city stress-test suite."""
    eval_splits = ("test_a", "test_b", "test_c")
    split_labels = _build_part3_split_labels(pred_dir)

    metric_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    triage_rows: list[dict[str, Any]] = []
    calib_frames: list[pl.DataFrame] = []
    boot_rows: list[dict[str, Any]] = []

    for split_idx, split_name in enumerate(eval_splits):
        pred_path = pred_dir / f"{split_name}_predictions.parquet"
        if not pred_path.exists():
            continue
        df = pl.read_parquet(pred_path)
        y_true = df["target_neg"].to_numpy().astype(np.int8)
        n_rows = df.height
        n_pos = int(y_true.sum())
        base_rate = float(y_true.mean()) if n_rows > 0 else 0.0
        split_label = split_labels.get(split_name, split_name)

        # Reference M1 metrics for deltas
        m1_roc = float("nan")
        m1_pr = float("nan")
        if "prob_m1" in df.columns and 0 < n_pos < n_rows:
            m1_prob = df["prob_m1"].to_numpy().astype(np.float64)
            m1_roc = float(roc_auc_score(y_true, m1_prob))
            m1_pr = float(average_precision_score(y_true, m1_prob))

        for model_key in MODEL_ORDER:
            col = f"prob_{model_key}"
            if col not in df.columns:
                continue
            y_prob = df[col].to_numpy().astype(np.float64)
            roc = float(roc_auc_score(y_true, y_prob)) if 0 < n_pos < n_rows else float("nan")
            pr = (
                float(average_precision_score(y_true, y_prob))
                if 0 < n_pos < n_rows
                else float("nan")
            )
            brier = float(brier_score_loss(y_true, y_prob))
            ece, cal_df = compute_ece(y_true, y_prob, n_bins=10)
            top10_prec, top10_lift = compute_top_k_precision_lift(y_true, y_prob, frac=0.10)
            k10 = max(1, round(0.10 * n_rows))
            top10_rec = (top10_prec * k10 / n_pos) if n_pos > 0 else 0.0

            metric_rows.append(
                {
                    "split": split_name,
                    "split_label": split_label,
                    "model": model_key,
                    "model_label": MODEL_DISPLAY_NAMES.get(model_key, model_key),
                    "n_rows": n_rows,
                    "base_rate": round(base_rate, 5),
                    "roc_auc": _round_or_none(roc, 6),
                    "pr_auc": _round_or_none(pr, 6),
                    "delta_roc_vs_m1": _round_or_none(roc - m1_roc, 6),
                    "delta_pr_vs_m1": _round_or_none(pr - m1_pr, 6),
                    "brier": round(brier, 6),
                    "ece_10bin": round(ece, 6),
                    "top10_precision": round(top10_prec, 6),
                    "top10_recall": round(top10_rec, 6),
                    "top10_lift": round(top10_lift, 4),
                }
            )

            if model_key in {"m1", "m2a", "m3"}:
                calib_frames.append(
                    cal_df.with_columns(
                        pl.lit(split_name).alias("split"),
                        pl.lit(split_label).alias("split_label"),
                        pl.lit(model_key).alias("model"),
                    ).select(
                        [
                            "split",
                            "split_label",
                            "model",
                            "bin",
                            "bin_lo",
                            "bin_hi",
                            "n",
                            "mean_pred",
                            "mean_true",
                            "abs_gap",
                        ]
                    )
                )

            if model_key in {"m0", "m1", "m2a", "m3", "m3_plus"}:
                for frac in PART3_TRIAGE_FRACS:
                    prec, lift = compute_top_k_precision_lift(y_true, y_prob, frac=frac)
                    k_val = max(1, round(frac * n_rows))
                    rec = (prec * k_val / n_pos) if n_pos > 0 else 0.0
                    triage_rows.append(
                        {
                            "split": split_name,
                            "split_label": split_label,
                            "model": model_key,
                            "frac": frac,
                            "n_flagged": k_val,
                            "precision": round(prec, 5),
                            "recall": round(rec, 5),
                            "lift": round(lift, 4),
                        }
                    )

        # Two-sided cold-start slices
        df_sliced = df.with_columns(
            pl.when(pl.col("is_cold_start_user"))
            .then(pl.lit("cold_user_0"))
            .otherwise(pl.lit("repeat_user_1_plus"))
            .alias("user_segment")
        )
        for biz_bucket in ("cold_0", "low_1_9", "established_10_plus"):
            for user_seg in ("cold_user_0", "repeat_user_1_plus"):
                sub = df_sliced.filter(
                    (pl.col("biz_history_bucket") == biz_bucket)
                    & (pl.col("user_segment") == user_seg)
                )
                if sub.is_empty():
                    continue
                ys = sub["target_neg"].to_numpy().astype(np.int8)
                ns = sub.height
                nps = int(ys.sum())
                brs = float(ys.mean())
                for model_key in ("m1", "m2a", "m3", "m3_plus"):
                    col = f"prob_{model_key}"
                    if col not in sub.columns:
                        continue
                    ps = sub[col].to_numpy().astype(np.float64)
                    roc_s = float(roc_auc_score(ys, ps)) if 0 < nps < ns else float("nan")
                    pr_s = float(average_precision_score(ys, ps)) if 0 < nps < ns else float("nan")
                    brier_s = float(brier_score_loss(ys, ps))
                    ece_s, _ = compute_ece(ys, ps, n_bins=10)
                    p10_s, l10_s = compute_top_k_precision_lift(ys, ps, frac=0.10)
                    slice_rows.append(
                        {
                            "split": split_name,
                            "split_label": split_label,
                            "biz_history_bucket": biz_bucket,
                            "user_segment": user_seg,
                            "model": model_key,
                            "n_rows": ns,
                            "base_rate": round(brs, 5),
                            "roc_auc": _round_or_none(roc_s, 6),
                            "pr_auc": _round_or_none(pr_s, 6),
                            "brier": round(brier_s, 6),
                            "ece_10bin": round(ece_s, 6),
                            "top10_precision": round(p10_s, 5),
                            "top10_lift": round(l10_s, 4),
                        }
                    )

        # Bootstraps on drift (Test B) and unseen-city (Test C) holdouts
        if split_name in {"test_b", "test_c"} and 0 < n_pos < n_rows:
            print(
                f"Running {n_bootstraps:,} paired & clustered bootstraps on {split_name}...",
                flush=True,
            )
            biz_ids = df["business_id"].to_numpy()
            for c_idx, (cand, ref) in enumerate(PART3_BOOTSTRAP_COMPARISONS):
                cand_col, ref_col = f"prob_{cand}", f"prob_{ref}"
                if cand_col not in df.columns or ref_col not in df.columns:
                    continue
                print(f"  - [{split_name}] Comparing {cand} vs {ref}...", flush=True)
                res = run_paired_bootstrap(
                    y_true=y_true,
                    prob_cand=df[cand_col].to_numpy(),
                    prob_ref=df[ref_col].to_numpy(),
                    business_ids=biz_ids,
                    n_draws=n_bootstraps,
                    seed=seed + split_idx * 1000 + c_idx * 101,
                )
                for r in res:
                    boot_rows.append(
                        {
                            "split": split_name,
                            "split_label": split_label,
                            "candidate": cand,
                            "reference": ref,
                            "comparison": f"{cand} - {ref}",
                            **r,
                        }
                    )

    if not metric_rows:
        raise FileNotFoundError(
            f"No Part 3 prediction parquet files found in {pred_dir} "
            "(expected test_a_predictions.parquet, test_b_predictions.parquet, "
            "and/or test_c_predictions.parquet)."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    outputs: list[tuple[str, pl.DataFrame]] = [
        ("generalization_metrics_part3.csv", pl.DataFrame(metric_rows)),
        ("cold_start_slices_part3.csv", pl.DataFrame(slice_rows)),
        ("triage_curves_part3.csv", pl.DataFrame(triage_rows)),
    ]
    if calib_frames:
        outputs.append(("calibration_drift_part3.csv", pl.concat(calib_frames)))
    if boot_rows:
        outputs.append(("generalization_bootstraps_part3.csv", pl.DataFrame(boot_rows)))

    for filename, frame in outputs:
        dest = out_dir / filename
        frame.write_csv(dest)
        written[filename] = dest
    return written
