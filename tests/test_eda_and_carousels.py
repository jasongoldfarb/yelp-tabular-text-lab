"""End-to-end synthetic tests for Part 1 EDA aggregation and 2-slide PDF carousel generation."""

from __future__ import annotations

import csv
import os
from pathlib import Path

from yelp_lab.build import build_metro_datasets
from yelp_lab.carousels import build_part1_carousel
from yelp_lab.constants import FORBIDDEN_AGGREGATE_COLUMNS
from yelp_lab.eda import run_part1_eda

EXPECTED_PART1_CSVS = (
    "raw_table_profile.csv",
    "nested_field_missingness.csv",
    "yearly_base_rate_and_cold_start.csv",
    "split_summary.csv",
    "category_and_price_breakdown.csv",
    "cold_start_2x2_matrix.csv",
    "snapshot_vs_pit_divergence.csv",
)


def test_part1_eda_and_carousel_end_to_end_on_synthetic(
    synthetic_raw_dir: Path, tmp_path: Path
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(tmp_path / "mplcache"))

    data_dir = tmp_path / "local"
    results_dir = tmp_path / "results"
    part1_dir = results_dir / "part1"

    build_metro_datasets(
        raw_dir=synthetic_raw_dir,
        out_dir=data_dir,
        primary_metro="Philadelphia",
        holdout_metro="Tampa",
    )
    written = run_part1_eda(
        raw_dir=synthetic_raw_dir,
        data_dir=data_dir,
        out_dir=part1_dir,
        primary_metro="Philadelphia",
        holdout_metro="Tampa",
    )

    assert set(written.keys()) == set(EXPECTED_PART1_CSVS)
    for filename in EXPECTED_PART1_CSVS:
        csv_path = part1_dir / filename
        assert csv_path.exists()
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        assert len(rows) >= 2, f"Expected header + data rows in {filename}"
        header_lower = {col.strip().lower() for col in rows[0]}
        assert header_lower.isdisjoint(FORBIDDEN_AGGREGATE_COLUMNS), (
            f"Forbidden row-level column in {filename}"
        )

    out_pdf = results_dir / "carousels" / "part1_eda_carousel.pdf"
    preview_dir = tmp_path / "previews"
    pdf_path = build_part1_carousel(
        results_dir=results_dir,
        out_pdf=out_pdf,
        preview_dir=preview_dir,
    )
    assert pdf_path.exists()
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF")
    assert b"/Count 2" in pdf_bytes
    assert (preview_dir / "part1_slide1.png").exists()
    assert (preview_dir / "part1_slide2.png").exists()
