"""Tests validating the synthetic 5-table Yelp fixtures and CLI scaffold."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from tests.fixtures.synthetic_yelp import build_synthetic_yelp_tables
from yelp_lab.cli import build_parser
from yelp_lab.constants import (
    DEFAULT_HOLDOUT_METRO,
    DEFAULT_PRIMARY_METRO,
    LEAKAGE_EXCLUDED_FIELDS,
    RAW_YELP_FILES,
)


def _read_ndjson(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def test_committed_synthetic_fixtures_exist_and_match_generator(synthetic_raw_dir: Path) -> None:
    expected = build_synthetic_yelp_tables()
    for table_name, filename in RAW_YELP_FILES.items():
        path = synthetic_raw_dir / filename
        assert path.exists(), f"Missing synthetic fixture: {path}"
        actual_rows = _read_ndjson(path)
        assert actual_rows == expected[table_name], (
            f"Committed fixture {filename} drifted from build_synthetic_yelp_tables()"
        )


def test_synthetic_fixtures_readable_by_polars(synthetic_raw_dir: Path) -> None:
    for table_name, filename in RAW_YELP_FILES.items():
        df = pl.read_ndjson(synthetic_raw_dir / filename)
        assert df.height > 0, f"Empty table: {table_name}"


def test_synthetic_fixtures_cover_all_splits_and_edge_cases(synthetic_raw_dir: Path) -> None:
    businesses = _read_ndjson(synthetic_raw_dir / RAW_YELP_FILES["business"])
    reviews = _read_ndjson(synthetic_raw_dir / RAW_YELP_FILES["review"])
    users = _read_ndjson(synthetic_raw_dir / RAW_YELP_FILES["user"])
    tips = _read_ndjson(synthetic_raw_dir / RAW_YELP_FILES["tip"])
    checkins = _read_ndjson(synthetic_raw_dir / RAW_YELP_FILES["checkin"])

    cities = {b["city"] for b in businesses}
    assert {DEFAULT_PRIMARY_METRO, DEFAULT_HOLDOUT_METRO, "Austin"}.issubset(cities)

    # Nested JSON quirks: null attributes, null hours, null categories, late-night hours
    assert any(b["attributes"] is None for b in businesses)
    assert any(b["hours"] is None for b in businesses)
    assert any(b["categories"] is None for b in businesses)

    # Referential integrity on synthetic reviews
    biz_by_id = {b["business_id"]: b for b in businesses}
    user_ids = {u["user_id"] for u in users}
    assert all(r["business_id"] in biz_by_id for r in reviews)
    assert all(r["user_id"] in user_ids for r in reviews)

    # Temporal split coverage for primary metro (Philadelphia)
    phl_years = {
        int(r["date"][:4])
        for r in reviews
        if biz_by_id[r["business_id"]]["city"] == DEFAULT_PRIMARY_METRO
    }
    assert {2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021}.issubset(phl_years)

    # Holdout metro (Tampa) coverage: warm-up (< 2019) and Test C (2019)
    tpa_years = {
        int(r["date"][:4])
        for r in reviews
        if biz_by_id[r["business_id"]]["city"] == DEFAULT_HOLDOUT_METRO
    }
    assert {2018, 2019}.issubset(tpa_years)

    # Exact timestamp tie exists for point-in-time strict-inequality testing
    biz_timestamps = [(r["business_id"], r["date"]) for r in reviews]
    assert len(biz_timestamps) > len(set(biz_timestamps)), "Expected at least one timestamp tie"

    # Cold-start coverage: at least one business has zero tips and zero checkins
    tip_biz = {t["business_id"] for t in tips}
    checkin_biz = {c["business_id"] for c in checkins}
    assert len(set(biz_by_id) - tip_biz) > 0
    assert len(set(biz_by_id) - checkin_biz) > 0


def test_leakage_excluded_fields_present_in_raw_schema(synthetic_raw_dir: Path) -> None:
    for table_name, banned_cols in LEAKAGE_EXCLUDED_FIELDS.items():
        rows = _read_ndjson(synthetic_raw_dir / RAW_YELP_FILES[table_name])
        sample_keys = set(rows[0].keys())
        for col in banned_cols:
            assert col in sample_keys, (
                f"Expected raw leakage column '{table_name}.{col}' in synthetic fixture"
            )


def test_cli_parser_accepts_build_arguments() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "build",
            "--raw-dir",
            "data/raw",
            "--metro",
            "Philadelphia",
            "--holdout-metro",
            "Nashville",
        ]
    )
    assert args.command == "build"
    assert args.metro == "Philadelphia"
    assert args.holdout_metro == "Nashville"


def test_cli_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--version"])
    assert exc_info.value.code == 0
    assert "yelp-lab" in capsys.readouterr().out
