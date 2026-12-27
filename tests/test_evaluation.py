"""Tests for Part 2 evaluation metrics, tie handling, bootstraps, and --eval-only export."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from yelp_lab.benchmark import run_benchmark
from yelp_lab.build import build_metro_datasets
from yelp_lab.carousels import build_part2_carousel, build_part3_carousel
from yelp_lab.constants import FORBIDDEN_AGGREGATE_COLUMNS
from yelp_lab.evaluation import (
    compute_ece,
    compute_top_k_precision_lift,
    evaluate_part2,
    evaluate_part3,
    run_paired_bootstrap,
)


def _mock_encoder(texts: Sequence[str], dim: int = 8) -> np.ndarray:
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for i, text in enumerate(texts):
        for w in text.lower().split():
            out[i, sum(ord(c) for c in w) % dim] += 1.0
        n = float(np.linalg.norm(out[i]))
        if n > 0:
            out[i] /= n
    return out.astype(np.float16)


def test_compute_ece_perfect_and_miscalibrated() -> None:
    y = np.array([0, 0, 1, 1])
    p_perfect = np.array([0.05, 0.05, 0.95, 0.95])
    ece_perf, cal_df = compute_ece(y, p_perfect, n_bins=10)
    assert ece_perf == pytest.approx(0.05)
    assert cal_df.height == 10

    p_bad = np.array([0.95, 0.95, 0.05, 0.05])
    ece_bad, _ = compute_ece(y, p_bad, n_bins=10)
    assert ece_bad == pytest.approx(0.95)


def test_top_k_tie_handling_is_order_invariant() -> None:
    # 10 items, all tied at 0.5, 3 positives -> precision at top 10% (k=1) must be 0.30, lift 1.0
    y = np.array([1, 0, 0, 1, 0, 0, 0, 1, 0, 0])
    p = np.full(10, 0.5)
    prec_a, lift_a = compute_top_k_precision_lift(y, p, frac=0.10)
    prec_b, lift_b = compute_top_k_precision_lift(y[::-1], p[::-1], frac=0.10)
    assert prec_a == pytest.approx(0.30)
    assert lift_a == pytest.approx(1.0)
    assert prec_a == pytest.approx(prec_b)
    assert lift_a == pytest.approx(lift_b)

    # Partial tie across boundary: top 20% (k=2) where 1 is strictly above (pos) and 4 tied (2 pos)
    y2 = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    p2 = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
    prec2, lift2 = compute_top_k_precision_lift(y2, p2, frac=0.20)
    # Expected pos in top 2 = 1 + 1 * (2 / 4) = 1.5 -> prec = 0.75, lift = 0.75 / 0.30 = 2.5
    assert prec2 == pytest.approx(0.75)
    assert lift2 == pytest.approx(2.5)


def test_paired_bootstrap_detects_clear_improvement() -> None:
    rng = np.random.default_rng(7)
    n = 400
    y = rng.integers(0, 2, size=n)
    biz = np.array([f"b_{i % 40}" for i in range(n)])
    p_ref = np.clip(0.5 + rng.normal(0, 0.1, size=n), 0.01, 0.99)
    p_cand = np.clip(np.where(y == 1, 0.75, 0.25) + rng.normal(0, 0.1, size=n), 0.01, 0.99)

    rows = run_paired_bootstrap(
        y_true=y,
        prob_cand=p_cand,
        prob_ref=p_ref,
        business_ids=biz,
        n_draws=200,
        seed=42,
        n_jobs=1,
    )
    assert len(rows) == 8  # 4 metrics x 2 schemes
    for r in rows:
        if r["metric"] == "delta_roc_auc":
            assert r["delta_point"] > 0.3
            assert r["ci95_low"] > 0.2
            assert r["ci95_high"] <= 1.0
        elif r["metric"] == "delta_brier":
            assert r["delta_point"] < -0.1
            assert r["ci95_high"] < 0.0


def test_evaluate_part2_eval_only_end_to_end(synthetic_raw_dir: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "local"
    pred_dir = tmp_path / "preds"
    results_dir = tmp_path / "results_part2"
    build_metro_datasets(synthetic_raw_dir, data_dir, "Philadelphia", "Tampa")
    run_benchmark(
        data_dir=data_dir,
        out_dir=pred_dir,
        results_dir=results_dir,
        primary_metro="Philadelphia",
        holdout_metro="Tampa",
        with_embeddings=True,
        encoder_fn=_mock_encoder,
    )

    written = evaluate_part2(pred_dir=pred_dir, out_dir=results_dir, n_bootstraps=50, seed=42)
    assert set(written.keys()) == {
        "model_metrics_part2.csv",
        "calibration_curves.csv",
        "paired_bootstrap_deltas.csv",
    }
    for csv_path in written.values():
        df = pl.read_csv(csv_path)
        assert df.height > 0
        assert {c.lower() for c in df.columns}.isdisjoint(FORBIDDEN_AGGREGATE_COLUMNS)


def test_part2_carousel_pdf_generation(synthetic_raw_dir: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "local"
    pred_dir = tmp_path / "preds"
    results_root = tmp_path / "results"
    part2_dir = results_root / "part2"
    build_metro_datasets(synthetic_raw_dir, data_dir, "Philadelphia", "Tampa")
    run_benchmark(
        data_dir=data_dir,
        out_dir=pred_dir,
        results_dir=part2_dir,
        primary_metro="Philadelphia",
        holdout_metro="Tampa",
        with_embeddings=True,
        encoder_fn=_mock_encoder,
    )
    evaluate_part2(pred_dir=pred_dir, out_dir=part2_dir, n_bootstraps=30, seed=7)

    out_pdf = results_root / "carousels" / "part2_text_ladder_carousel.pdf"
    preview_dir = tmp_path / "previews"
    pdf_path = build_part2_carousel(
        results_dir=results_root,
        out_pdf=out_pdf,
        preview_dir=preview_dir,
    )
    assert pdf_path.exists()
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF")
    assert b"/Count 2" in pdf_bytes
    assert (preview_dir / "part2_slide1.png").exists()
    assert (preview_dir / "part2_slide2.png").exists()


def test_evaluate_part3_and_carousel_end_to_end(synthetic_raw_dir: Path, tmp_path: Path) -> None:
    data_dir = tmp_path / "local"
    pred_dir = tmp_path / "preds"
    results_root = tmp_path / "results"
    part2_dir = results_root / "part2"
    part3_dir = results_root / "part3"
    build_metro_datasets(synthetic_raw_dir, data_dir, "Philadelphia", "Tampa")
    run_benchmark(
        data_dir=data_dir,
        out_dir=pred_dir,
        results_dir=part2_dir,
        primary_metro="Philadelphia",
        holdout_metro="Tampa",
        with_embeddings=True,
        encoder_fn=_mock_encoder,
    )

    written = evaluate_part3(pred_dir=pred_dir, out_dir=part3_dir, n_bootstraps=30, seed=11)
    expected = {
        "generalization_metrics_part3.csv",
        "cold_start_slices_part3.csv",
        "triage_curves_part3.csv",
        "calibration_drift_part3.csv",
        "generalization_bootstraps_part3.csv",
    }
    assert expected.issubset(set(written.keys()))
    for csv_path in written.values():
        df = pl.read_csv(csv_path)
        assert df.height > 0
        assert {c.lower() for c in df.columns}.isdisjoint(FORBIDDEN_AGGREGATE_COLUMNS)

    out_pdf = results_root / "carousels" / "part3_generalization_carousel.pdf"
    preview_dir = tmp_path / "previews_p3"
    pdf_path = build_part3_carousel(
        results_dir=results_root,
        out_pdf=out_pdf,
        preview_dir=preview_dir,
    )
    assert pdf_path.exists()
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF")
    assert b"/Count 2" in pdf_bytes
    assert (preview_dir / "part3_slide1.png").exists()
    assert (preview_dir / "part3_slide2.png").exists()
