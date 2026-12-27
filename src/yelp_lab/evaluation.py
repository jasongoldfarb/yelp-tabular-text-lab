"""Reproducible --eval-only metrics, calibration, top-10% lift, and paired bootstraps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from yelp_lab.benchmark import MODEL_DISPLAY_NAMES

MODEL_ORDER: tuple[str, ...] = ("m0", "m1", "m1_plus", "m2a", "m2b", "m3", "m3_plus")
DEFAULT_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("m1_plus", "m1"),
    ("m2a", "m1"),
    ("m2b", "m1"),
    ("m3", "m1"),
    ("m3_plus", "m1"),
    ("m3", "m2a"),
)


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
    k = max(1, int(round(n * frac)))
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
                    "delta_point": round(float(observed[m_idx]), 6),
                    "ci95_low": round(lo, 6),
                    "ci95_high": round(hi, 6),
                    "p_two_sided": round(p_zero, 5),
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
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = pred_dir / "runtime_and_manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    timings = manifest.get("timings_seconds", {})

    metric_rows: list[dict[str, Any]] = []
    calib_frames: list[pl.DataFrame] = []
    test_a_df: pl.DataFrame | None = None

    for split_name in ("val", "test_a"):
        pred_path = pred_dir / f"{split_name}_predictions.parquet"
        if not pred_path.exists():
            continue
        df = pl.read_parquet(pred_path)
        if split_name == "test_a":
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
                    "roc_auc": round(roc, 6),
                    "pr_auc": round(pr, 6),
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

    written: dict[str, Path] = {}
    metrics_path = out_dir / "model_metrics_part2.csv"
    pl.DataFrame(metric_rows).write_csv(metrics_path)
    written["model_metrics_part2.csv"] = metrics_path

    if calib_frames:
        cal_path = out_dir / "calibration_curves.csv"
        pl.concat(calib_frames).write_csv(cal_path)
        written["calibration_curves.csv"] = cal_path

    if test_a_df is not None:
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
