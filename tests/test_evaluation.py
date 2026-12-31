"""Tests for Part 2 evaluation metrics, tie handling, bootstraps, and --eval-only export."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import pytest

from tests.helpers import execute_notebook_in_memory, mock_encoder
from yelp_lab.benchmark import run_benchmark
from yelp_lab.build import build_metro_datasets
from yelp_lab.carousels import (
    _render_part3_slide2,
    build_part1_carousel,
    build_part2_carousel,
    build_part3_carousel,
)
from yelp_lab.cli import main as cli_main
from yelp_lab.constants import FORBIDDEN_AGGREGATE_COLUMNS
from yelp_lab.eda import run_part1_eda
from yelp_lab.evaluation import (
    _build_part3_split_labels,
    compute_ece,
    compute_top_k_precision_lift,
    evaluate_part2,
    evaluate_part3,
    run_paired_bootstrap,
)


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
        encoder_fn=mock_encoder,
    )

    written = evaluate_part2(pred_dir=pred_dir, out_dir=results_dir, n_bootstraps=50, seed=42)
    assert set(written.keys()) == {
        "model_metrics_part2.csv",
        "calibration_curves.csv",
        "threshold_operating_points.csv",
        "paired_bootstrap_deltas.csv",
    }
    for csv_path in written.values():
        df = pl.read_csv(csv_path)
        assert df.height > 0
        assert {c.lower() for c in df.columns}.isdisjoint(FORBIDDEN_AGGREGATE_COLUMNS)

    ops_df = pl.read_csv(results_dir / "threshold_operating_points.csv")
    assert ops_df.columns == [
        "split",
        "model",
        "model_label",
        "operating_point",
        "threshold",
        "flagged_rate",
        "precision",
        "recall",
        "f1",
        "lift",
    ]
    assert set(ops_df["operating_point"].unique().to_list()) == {
        "default_050",
        "val_max_f1",
        "top10_triage",
    }
    assert ops_df.height == 7 * 3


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
        encoder_fn=mock_encoder,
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
        encoder_fn=mock_encoder,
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


def test_evaluate_raises_on_empty_pred_dir(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty_preds"
    empty_dir.mkdir()
    out_p2 = tmp_path / "out_p2"
    out_p3 = tmp_path / "out_p3"
    with pytest.raises(FileNotFoundError, match="No Part 2 prediction parquet files"):
        evaluate_part2(pred_dir=empty_dir, out_dir=out_p2, n_bootstraps=10)
    with pytest.raises(FileNotFoundError, match="No Part 3 prediction parquet files"):
        evaluate_part3(pred_dir=empty_dir, out_dir=out_p3, n_bootstraps=10)
    assert not out_p2.exists()
    assert not out_p3.exists()

    # _build_part3_split_labels normalizes "City, ST" values cleanly
    manifest_dir = tmp_path / "manifest_only"
    manifest_dir.mkdir()
    (manifest_dir / "runtime_and_manifest.json").write_text(
        json.dumps({"primary_metro": "Philadelphia, PA", "holdout_metro": "New Orleans, LA"}),
        encoding="utf-8",
    )
    labels = _build_part3_split_labels(manifest_dir)
    assert labels["test_a"] == "Philly 2019 (Test A)"
    assert labels["test_b"] == "Philly 2020-21 COVID (Test B)"
    assert labels["test_c"] == "New Orleans 2019 Holdout (Test C)"


def test_with_embeddings_false_end_to_end_and_notebooks(
    synthetic_raw_dir: Path, repo_root: Path, tmp_path: Path
) -> None:
    data_dir = tmp_path / "local"
    pred_dir = tmp_path / "preds"
    results_root = tmp_path / "results"
    build_metro_datasets(synthetic_raw_dir, data_dir, "Philadelphia", "Tampa")
    run_part1_eda(
        raw_dir=synthetic_raw_dir,
        data_dir=data_dir,
        out_dir=results_root / "part1",
    )
    manifest = run_benchmark(
        data_dir=data_dir,
        out_dir=pred_dir,
        results_dir=results_root / "part2",
        with_embeddings=False,
    )
    assert "m3" not in manifest["models"]
    assert "m3_plus" not in manifest["models"]

    evaluate_part2(pred_dir=pred_dir, out_dir=results_root / "part2", n_bootstraps=20, seed=5)
    evaluate_part3(pred_dir=pred_dir, out_dir=results_root / "part3", n_bootstraps=20, seed=5)

    p2_pdf = build_part2_carousel(
        results_dir=results_root, out_pdf=results_root / "carousels" / "p2.pdf"
    )
    p3_pdf = build_part3_carousel(
        results_dir=results_root, out_pdf=results_root / "carousels" / "p3.pdf"
    )
    assert b"/Count 2" in p2_pdf.read_bytes()
    assert b"/Count 2" in p3_pdf.read_bytes()

    # Verify Part 3 Slide 2 selects M2a cleanly without interleaving multiple models
    triage_df = pl.read_csv(results_root / "part3" / "triage_curves_part3.csv")
    slices_df = pl.read_csv(results_root / "part3" / "cold_start_slices_part3.csv")
    metrics_df = pl.read_csv(results_root / "part3" / "generalization_metrics_part3.csv")
    fig_s2 = _render_part3_slide2(triage_df, slices_df, metrics_df=metrics_df)
    try:
        all_texts = [t.get_text() for t in fig_s2.axes[0].texts]
        assert any("M2a TF-IDF" in t for t in all_texts)
        assert not any("21.6%" in t or "23.2%" in t or "24.8%" in t for t in all_texts)
        # Triage panel is axes[1]; each split line must have one point per frac (monotonic x)
        triage_ax = fig_s2.axes[1]
        data_lines = [ln for ln in triage_ax.get_lines() if len(ln.get_xdata()) > 2]
        assert len(data_lines) == 3
        for ln in data_lines:
            xs = np.asarray(ln.get_xdata(), dtype=float)
            assert np.all(np.diff(xs) > 0), "Expected strictly increasing frac without sawtooth"
    finally:
        plt.close(fig_s2)

    for nb_name in (
        "part1_yelp_eda_and_joins.ipynb",
        "part2_text_in_tabular_lab.ipynb",
        "part3_generalization_stress_test.ipynb",
    ):
        execute_notebook_in_memory(repo_root / "notebooks" / nb_name, results_root)

    # Sparse cold-start matrices, empty top terms, and skewed bootstrap CIs (ci95_low > delta_point)
    cm_path = results_root / "part1" / "cold_start_2x2_matrix.csv"
    pl.read_csv(cm_path).head(2).write_csv(cm_path)
    ts_path = results_root / "part2" / "top_text_signals.csv"
    pl.DataFrame(
        schema={"direction": pl.String, "rank": pl.Int64, "term": pl.String, "coef": pl.Float64}
    ).write_csv(ts_path)
    for boot_path in (
        results_root / "part2" / "paired_bootstrap_deltas.csv",
        results_root / "part3" / "generalization_bootstraps_part3.csv",
    ):
        bdf = pl.read_csv(boot_path).with_columns(
            (pl.col("delta_point") + 0.05).alias("ci95_low"),
            (pl.col("delta_point") + 0.10).alias("ci95_high"),
        )
        bdf.write_csv(boot_path)
    cs_path = results_root / "part3" / "cold_start_slices_part3.csv"
    pl.read_csv(cs_path).filter(pl.col("split") == "test_a").head(2).write_csv(cs_path)

    for nb_name in (
        "part1_yelp_eda_and_joins.ipynb",
        "part2_text_in_tabular_lab.ipynb",
        "part3_generalization_stress_test.ipynb",
    ):
        execute_notebook_in_memory(repo_root / "notebooks" / nb_name, results_root)


def test_custom_holdout_metro_pipeline_carousels_and_notebooks(
    synthetic_raw_dir: Path, repo_root: Path, tmp_path: Path
) -> None:
    data_dir = tmp_path / "local"
    pred_dir = tmp_path / "preds"
    results_root = tmp_path / "results"
    build_metro_datasets(synthetic_raw_dir, data_dir, "Philadelphia, PA", "Austin, TX")
    run_part1_eda(
        raw_dir=synthetic_raw_dir,
        data_dir=data_dir,
        out_dir=results_root / "part1",
    )
    run_benchmark(
        data_dir=data_dir,
        out_dir=pred_dir,
        results_dir=results_root / "part2",
        with_embeddings=True,
        encoder_fn=mock_encoder,
    )
    evaluate_part2(pred_dir=pred_dir, out_dir=results_root / "part2", n_bootstraps=20, seed=9)
    evaluate_part3(pred_dir=pred_dir, out_dir=results_root / "part3", n_bootstraps=20, seed=9)

    p3_metrics = pl.read_csv(results_root / "part3" / "generalization_metrics_part3.csv")
    test_c_labels = set(p3_metrics.filter(pl.col("split") == "test_c")["split_label"].to_list())
    assert test_c_labels == {"Austin 2019 Holdout (Test C)"}

    for builder, name in (
        (build_part1_carousel, "p1.pdf"),
        (build_part2_carousel, "p2.pdf"),
        (build_part3_carousel, "p3.pdf"),
    ):
        pdf = builder(results_dir=results_root, out_pdf=results_root / "carousels" / name)
        assert b"/Count 2" in pdf.read_bytes()

    for nb_name in (
        "part1_yelp_eda_and_joins.ipynb",
        "part2_text_in_tabular_lab.ipynb",
        "part3_generalization_stress_test.ipynb",
    ):
        execute_notebook_in_memory(repo_root / "notebooks" / nb_name, results_root)


def test_cli_full_pipeline_manifest_auto_resolution_and_notebooks(
    synthetic_raw_dir: Path, repo_root: Path, tmp_path: Path
) -> None:
    data_dir = tmp_path / "local"
    pred_dir = data_dir / "predictions"
    results_root = tmp_path / "results"
    carousels_dir = results_root / "carousels"

    assert (
        cli_main(
            [
                "build",
                "--raw-dir",
                str(synthetic_raw_dir),
                "--out-dir",
                str(data_dir),
                "--metro",
                "Philadelphia, PA",
                "--holdout-metro",
                "Tampa, FL",
            ]
        )
        == 0
    )
    # Omit --metro / --holdout-metro on eda & benchmark to verify manifest.json auto-resolution
    assert (
        cli_main(
            [
                "eda",
                "--raw-dir",
                str(synthetic_raw_dir),
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(results_root / "part1"),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "benchmark",
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(pred_dir),
                "--results-dir",
                str(results_root / "part2"),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "evaluate",
                "--part",
                "2",
                "--pred-dir",
                str(pred_dir),
                "--out-dir",
                str(results_root / "part2"),
                "--eval-only",
                "--n-bootstraps",
                "20",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "evaluate",
                "--part",
                "3",
                "--pred-dir",
                str(pred_dir),
                "--out-dir",
                str(results_root / "part3"),
                "--eval-only",
                "--n-bootstraps",
                "20",
            ]
        )
        == 0
    )
    for part in ("1", "2", "3"):
        assert (
            cli_main(
                [
                    "carousels",
                    "--part",
                    part,
                    "--results-dir",
                    str(results_root),
                    "--out-dir",
                    str(carousels_dir),
                ]
            )
            == 0
        )
    assert (carousels_dir / "part1_eda_carousel.pdf").exists()
    assert (carousels_dir / "part2_text_ladder_carousel.pdf").exists()
    assert (carousels_dir / "part3_generalization_carousel.pdf").exists()

    # Also verify all 3 notebooks execute cleanly on the full with_embeddings=True outputs
    run_benchmark(
        data_dir=data_dir,
        out_dir=pred_dir,
        results_dir=results_root / "part2",
        with_embeddings=True,
        encoder_fn=mock_encoder,
    )
    evaluate_part2(pred_dir=pred_dir, out_dir=results_root / "part2", n_bootstraps=20, seed=1)
    evaluate_part3(pred_dir=pred_dir, out_dir=results_root / "part3", n_bootstraps=20, seed=1)
    for nb_name in (
        "part1_yelp_eda_and_joins.ipynb",
        "part2_text_in_tabular_lab.ipynb",
        "part3_generalization_stress_test.ipynb",
    ):
        execute_notebook_in_memory(repo_root / "notebooks" / nb_name, results_root)
