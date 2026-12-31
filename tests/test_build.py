"""Tests for streaming metro extraction, nested JSON parsing, and cross-metro schema parity."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from yelp_lab.build import (
    _parse_hhmm,
    build_metro_datasets,
    parse_business_attributes,
    parse_business_hours,
    parse_metro_spec,
    resolve_metro_specs,
    sha256_file,
)
from yelp_lab.cli import main as cli_main
from yelp_lab.constants import LEAKAGE_EXCLUDED_FIELDS
from yelp_lab.point_in_time import MODEL_TABULAR_FEATURES


def test_parse_metro_spec_city_and_state() -> None:
    phl = parse_metro_spec("Philadelphia", role="primary")
    assert phl.city == "Philadelphia"
    assert phl.state is None
    assert phl.slug == "philadelphia"

    nola = parse_metro_spec("New Orleans, la", role="holdout")
    assert nola.city == "New Orleans"
    assert nola.state == "LA"
    assert nola.slug == "new_orleans_la"


def test_parse_business_attributes_handles_yelp_quirks() -> None:
    empty = parse_business_attributes(None)
    assert empty["has_attributes"] is False
    assert empty["price_range"] is None
    assert empty["alcohol"] == "unknown"
    assert empty["wifi"] == "unknown"

    parsed = parse_business_attributes(
        {
            "RestaurantsPriceRange2": "2",
            "OutdoorSeating": "True",
            "GoodForKids": "None",
            "Alcohol": "u'full_bar'",
            "WiFi": "'free'",
            "Ambience": "{'romantic': False, 'casual': True}",
            "BusinessParking": "{'garage': False, 'street': True}",
        }
    )
    assert parsed["has_attributes"] is True
    assert parsed["price_range"] == 2
    assert parsed["has_price_range"] is True
    assert parsed["outdoor_seating"] is True
    assert parsed["good_for_kids"] is None
    assert parsed["alcohol"] == "full_bar"
    assert parsed["wifi"] == "free"
    assert parsed["ambience_casual"] is True
    assert parsed["has_parking_any"] is True


def test_parse_business_hours_handles_late_night_wrap_and_24h() -> None:
    empty = parse_business_hours(None)
    assert empty["has_hours"] is False
    assert empty["n_days_open"] == 0
    assert empty["open_late"] is False

    late = parse_business_hours({"Friday": "11:0-1:0", "Monday": "8:0-17:30"})
    assert late["has_hours"] is True
    assert late["n_days_open"] == 2
    assert late["open_weekend"] is False
    assert late["open_late"] is True
    assert late["weekly_open_hours"] == pytest.approx(23.5)

    all_day = parse_business_hours({"Saturday": "0:0-0:0"})
    assert all_day["open_weekend"] is True
    assert all_day["open_late"] is True
    assert all_day["weekly_open_hours"] == pytest.approx(24.0)


def test_build_excludes_noise_city_and_snapshot_leakage(
    synthetic_raw_dir: Path, tmp_path: Path
) -> None:
    out_dir = tmp_path / "local"
    manifest = build_metro_datasets(
        raw_dir=synthetic_raw_dir,
        out_dir=out_dir,
        primary_metro="Philadelphia",
        holdout_metro="Tampa",
    )

    phl_dir = out_dir / "philadelphia"
    tpa_dir = out_dir / "tampa"
    phl_biz = pl.read_parquet(phl_dir / "businesses.parquet")
    tpa_biz = pl.read_parquet(tpa_dir / "businesses.parquet")
    phl_rev = pl.read_parquet(phl_dir / "reviews.parquet")
    phl_usr = pl.read_parquet(phl_dir / "users.parquet")
    phl_tip = pl.read_parquet(phl_dir / "tips.parquet")
    phl_mod = pl.read_parquet(phl_dir / "modeling_features.parquet")

    # Metro isolation: zero Austin records and zero cross-metro overlap
    assert set(phl_biz["city"].to_list()) == {"Philadelphia"}
    assert set(tpa_biz["city"].to_list()) == {"Tampa"}
    assert set(phl_biz["business_id"]).isdisjoint(set(tpa_biz["business_id"]))
    assert "syn_biz_aus_001" not in set(phl_biz["business_id"])
    assert "syn_biz_aus_001" not in set(tpa_biz["business_id"])

    # Exact 1-row-per-review cardinality (no fan-out from joins)
    assert phl_mod.height == phl_rev.height
    assert phl_mod["review_id"].n_unique() == phl_rev.height

    # Explicitly excluded snapshot & current-event leakage fields are absent
    for col in LEAKAGE_EXCLUDED_FIELDS["business"]:
        assert col not in phl_biz.columns
        assert col not in phl_mod.columns
    for col in LEAKAGE_EXCLUDED_FIELDS["user"]:
        assert col not in phl_usr.columns
        assert col not in phl_mod.columns
    for col in LEAKAGE_EXCLUDED_FIELDS["review"]:
        if col != "text":
            assert col not in phl_rev.columns
        assert col not in phl_mod.columns
    assert "stars" not in phl_mod.columns
    assert "compliment_count" not in phl_tip.columns

    # Manifest summarizes primary & holdout splits cleanly
    assert manifest["metros"]["primary"]["split_counts"] == {
        "test_a": 7,
        "test_b": 6,
        "train": 16,
        "val": 6,
        "warmup": 6,
    }
    assert manifest["metros"]["holdout"]["split_counts"] == {
        "test_c": 5,
        "test_c_warmup": 4,
    }


def test_cross_metro_schema_parity(synthetic_raw_dir: Path, tmp_path: Path) -> None:
    out_dir = tmp_path / "local"
    build_metro_datasets(
        raw_dir=synthetic_raw_dir,
        out_dir=out_dir,
        primary_metro="Philadelphia",
        holdout_metro="Tampa",
    )

    phl_mod = pl.read_parquet(out_dir / "philadelphia" / "modeling_features.parquet")
    tpa_mod = pl.read_parquet(out_dir / "tampa" / "modeling_features.parquet")
    assert phl_mod.schema == tpa_mod.schema

    phl_txt = pl.read_parquet(out_dir / "philadelphia" / "prior_texts.parquet")
    tpa_txt = pl.read_parquet(out_dir / "tampa" / "prior_texts.parquet")
    assert phl_txt.schema == tpa_txt.schema

    # Zero ID or metro-specific geography columns in MODEL_TABULAR_FEATURES
    forbidden_model_cols = {
        "business_id",
        "user_id",
        "review_id",
        "city",
        "state",
        "postal_code",
        "latitude",
        "longitude",
        "stars",
        "text",
        "target_neg",
    }
    assert forbidden_model_cols.isdisjoint(set(MODEL_TABULAR_FEATURES))


def test_build_manifest_sha256_and_determinism(synthetic_raw_dir: Path, tmp_path: Path) -> None:
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"

    manifest_a = build_metro_datasets(synthetic_raw_dir, out_a, "Philadelphia", "Tampa")
    manifest_b = build_metro_datasets(synthetic_raw_dir, out_b, "Philadelphia", "Tampa")

    for role in ("primary", "holdout"):
        hashes_a = manifest_a["metros"][role]["files_sha256"]
        hashes_b = manifest_b["metros"][role]["files_sha256"]
        assert hashes_a == hashes_b
        for rel_path, expected_hash in hashes_a.items():
            assert sha256_file(out_a / rel_path) == expected_hash


def test_build_cli_smoke(
    synthetic_raw_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "cli_out"
    exit_code = cli_main(
        [
            "build",
            "--raw-dir",
            str(synthetic_raw_dir),
            "--out-dir",
            str(out_dir),
            "--metro",
            "Philadelphia",
            "--holdout-metro",
            "Tampa",
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Philadelphia" in stdout
    assert "Tampa" in stdout
    manifest_path = out_dir / "manifest.json"
    assert manifest_path.exists()
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest_data["metros"].keys()) == {"primary", "holdout"}


def test_build_rejects_duplicate_metros_and_missing_city(
    synthetic_raw_dir: Path, tmp_path: Path
) -> None:
    with pytest.raises(ValueError, match="must be distinct"):
        build_metro_datasets(synthetic_raw_dir, tmp_path / "dup", "Philadelphia", "philadelphia")

    with pytest.raises(ValueError, match="No businesses matched"):
        build_metro_datasets(synthetic_raw_dir, tmp_path / "missing", "Philadelphia", "Atlantis")


def test_parse_metro_spec_validation_and_hhmm_bounds() -> None:
    with pytest.raises(ValueError, match="empty"):
        parse_metro_spec("   ", role="primary")
    with pytest.raises(ValueError, match="empty"):
        parse_metro_spec(", PA", role="primary")
    with pytest.raises(ValueError, match="empty"):
        parse_metro_spec("Philadelphia,", role="primary")
    with pytest.raises(ValueError, match="empty slug"):
        parse_metro_spec("!!!", role="primary")
    with pytest.raises(ValueError, match="Expected 'City' or 'City, ST'"):
        parse_metro_spec("Philadelphia, PA, USA", role="primary")
    with pytest.raises(ValueError, match="Expected 'City' or 'City, ST'"):
        parse_metro_spec("Philadelphia, PA, ", role="primary")

    assert _parse_hhmm("0:0") == 0
    assert _parse_hhmm("24:00") == 24 * 60
    assert _parse_hhmm("23:59") == 23 * 60 + 59
    assert _parse_hhmm("24:01") is None
    assert _parse_hhmm("24:59") is None
    assert _parse_hhmm("25:00") is None


def test_resolve_metro_specs_reads_manifest_city_state_and_falls_back(
    synthetic_raw_dir: Path, tmp_path: Path
) -> None:
    # Fallback to defaults when manifest.json does not exist
    prim_def, hold_def = resolve_metro_specs(tmp_path / "no_manifest")
    assert prim_def.slug == "philadelphia"
    assert hold_def.slug == "tampa"

    # Auto-resolve "City, ST" from manifest.json when omitted
    data_dir = tmp_path / "with_manifest"
    build_metro_datasets(synthetic_raw_dir, data_dir, "Philadelphia, PA", "Tampa, FL")
    prim_res, hold_res = resolve_metro_specs(data_dir)
    assert prim_res.city == "Philadelphia"
    assert prim_res.state == "PA"
    assert prim_res.slug == "philadelphia_pa"
    assert hold_res.city == "Tampa"
    assert hold_res.state == "FL"
    assert hold_res.slug == "tampa_fl"
