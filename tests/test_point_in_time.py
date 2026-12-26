"""Point-in-time invariance, strict timestamp-tie, rolling window, and cold-start tests."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from yelp_lab.build import extract_metro_tables, parse_metro_spec
from yelp_lab.point_in_time import (
    MODEL_TABULAR_FEATURES,
    build_point_in_time_features,
    build_prior_text_windows,
    iter_prior_text_documents,
)


def _assert_frames_equal_bitwise(left: pl.DataFrame, right: pl.DataFrame) -> None:
    assert left.schema == right.schema
    assert left.shape == right.shape
    for col in left.columns:
        assert left[col].equals(right[col], null_equal=True), f"Column {col!r} diverged"


@pytest.mark.parametrize(
    "anchor_ts",
    [
        datetime(2016, 6, 15, 12, 0, 0),  # Exact same-timestamp tie anchor
        datetime(2018, 7, 1, 0, 0, 0),  # Mid-validation anchor
        datetime(2019, 8, 12, 18, 0, 0),  # Cold-start business anchor
    ],
)
def test_point_in_time_future_perturbation_invariance(
    synthetic_raw_dir: Path, anchor_ts: datetime
) -> None:
    """Perturbing any event at t >= t_anchor must not alter features for <= t_anchor."""
    tables = extract_metro_tables(synthetic_raw_dir, parse_metro_spec("Philadelphia", "primary"))

    base_mod = build_point_in_time_features(
        businesses=tables["businesses"],
        reviews=tables["reviews"],
        users=tables["users"],
        tips=tables["tips"],
        checkins=tables["checkins"],
        metro_role="primary",
    )
    base_txt = build_prior_text_windows(reviews=tables["reviews"], tips=tables["tips"])

    # Perturb every review at t >= anchor_ts (flip stars, rewrite text) AND add future events
    mutated_reviews = tables["reviews"].with_columns(
        pl.when(pl.col("review_ts") >= anchor_ts)
        .then(pl.when(pl.col("stars") <= 2.0).then(5.0).otherwise(1.0))
        .otherwise(pl.col("stars"))
        .alias("stars"),
        pl.when(pl.col("review_ts") >= anchor_ts)
        .then(pl.lit("MUTATED FUTURE REVIEW TEXT WITH NEW VOCABULARY!!!"))
        .otherwise(pl.col("text"))
        .alias("text"),
    )
    mutated_reviews = mutated_reviews.with_columns(
        (pl.col("stars") <= 2.0).cast(pl.Int8).alias("target_neg")
    )
    extra_future_review = pl.DataFrame(
        {
            "review_id": ["syn_rev_future_injected"],
            "user_id": ["syn_usr_001"],
            "business_id": ["syn_biz_phl_001"],
            "stars": [1.0],
            "text": ["INJECTED FUTURE COMPLAINT"],
            "review_ts": [anchor_ts],
            "target_neg": [1],
        },
        schema=mutated_reviews.schema,
    )
    mutated_reviews = pl.concat([mutated_reviews, extra_future_review])

    extra_future_tip = pl.DataFrame(
        {
            "user_id": ["syn_usr_001"],
            "business_id": ["syn_biz_phl_001"],
            "text": ["INJECTED FUTURE TIP"],
            "tip_ts": [anchor_ts],
            "tip_id": ["syn_tip_future_injected"],
        },
        schema=tables["tips"].schema,
    )
    mutated_tips = pl.concat([tables["tips"], extra_future_tip])

    extra_future_checkin = pl.DataFrame(
        {
            "business_id": ["syn_biz_phl_001"],
            "checkin_ts": [anchor_ts],
        },
        schema=tables["checkins"].schema,
    )
    mutated_checkins = pl.concat([tables["checkins"], extra_future_checkin])

    pert_mod = build_point_in_time_features(
        businesses=tables["businesses"],
        reviews=mutated_reviews,
        users=tables["users"],
        tips=mutated_tips,
        checkins=mutated_checkins,
        metro_role="primary",
    )
    pert_txt = build_prior_text_windows(reviews=mutated_reviews, tips=mutated_tips)

    # Compare all original reviews at or before anchor_ts: all tabular features and all
    # prior-text features must be bitwise-identical even when the anchor row's own
    # stars/text were mutated and an extra event was injected at exact timestamp anchor_ts.
    orig_ids = (
        base_mod.filter(pl.col("review_ts") <= anchor_ts).select("review_id").to_series().to_list()
    )
    assert len(orig_ids) > 0

    feature_cols = ["review_id", *MODEL_TABULAR_FEATURES]
    _assert_frames_equal_bitwise(
        base_mod.filter(pl.col("review_id").is_in(orig_ids)).select(feature_cols),
        pert_mod.filter(pl.col("review_id").is_in(orig_ids)).select(feature_cols),
    )
    base_txt_slice = base_txt.filter(pl.col("review_id").is_in(orig_ids))
    pert_txt_slice = pert_txt.filter(pl.col("review_id").is_in(orig_ids))
    _assert_frames_equal_bitwise(base_txt_slice, pert_txt_slice)

    # Streamed text documents must also be bitwise-identical
    base_docs = list(
        iter_prior_text_documents(
            prior_windows=base_txt_slice, reviews=tables["reviews"], tips=tables["tips"]
        )
    )
    pert_docs = list(
        iter_prior_text_documents(
            prior_windows=pert_txt_slice, reviews=mutated_reviews, tips=mutated_tips
        )
    )
    assert base_docs == pert_docs


def test_exact_timestamp_tie_strict_inequality(synthetic_raw_dir: Path) -> None:
    """Two reviews at the exact same timestamp must not see each other in stats or prior text."""
    tables = extract_metro_tables(synthetic_raw_dir, parse_metro_spec("Philadelphia", "primary"))
    mod = build_point_in_time_features(
        businesses=tables["businesses"],
        reviews=tables["reviews"],
        users=tables["users"],
        tips=tables["tips"],
        checkins=tables["checkins"],
        metro_role="primary",
    )
    txt = build_prior_text_windows(reviews=tables["reviews"], tips=tables["tips"])

    r13 = mod.filter(pl.col("review_id") == "syn_rev_013").to_dicts()[0]
    r14 = mod.filter(pl.col("review_id") == "syn_rev_014").to_dicts()[0]
    r19 = mod.filter(pl.col("review_id") == "syn_rev_019").to_dicts()[0]

    # syn_biz_phl_001 has 4 strictly prior reviews before 2016-06-15 12:00:00
    # (syn_rev_001=5, syn_rev_002=4, syn_rev_007=5, syn_rev_008=2 -> mean=4.0, neg_rate=0.25)
    for row in (r13, r14):
        assert row["biz_prior_review_count"] == 4
        assert row["biz_prior_mean_stars"] == pytest.approx(4.0)
        assert row["biz_prior_neg_rate"] == pytest.approx(0.25)

    t13 = txt.filter(pl.col("review_id") == "syn_rev_013").to_dicts()[0]
    t14 = txt.filter(pl.col("review_id") == "syn_rev_014").to_dicts()[0]
    assert t13["prior_review_ids"] == t14["prior_review_ids"]
    assert "syn_rev_013" not in t14["prior_review_ids"]
    assert "syn_rev_014" not in t13["prior_review_ids"]

    # The next review for syn_biz_phl_001 (syn_rev_019 in 2017) sees both tied reviews
    assert r19["biz_prior_review_count"] == 6
    t19 = txt.filter(pl.col("review_id") == "syn_rev_019").to_dicts()[0]
    assert {"syn_rev_013", "syn_rev_014"}.issubset(set(t19["prior_review_ids"]))


def test_rolling_90d_window_boundaries() -> None:
    """Verify exact [t - 90d, t) boundaries for reviews, checkins, and tips."""
    businesses = pl.DataFrame(
        {
            "business_id": ["b1"],
            "is_open": pl.Series([1], dtype=pl.Int8),
            "has_attributes": [False],
            "n_attributes_present": pl.Series([0], dtype=pl.Int16),
            "price_range": pl.Series([None], dtype=pl.Int8),
            "has_price_range": [False],
            "outdoor_seating": pl.Series([None], dtype=pl.Boolean),
            "good_for_kids": pl.Series([None], dtype=pl.Boolean),
            "takeout": pl.Series([None], dtype=pl.Boolean),
            "delivery": pl.Series([None], dtype=pl.Boolean),
            "reservations": pl.Series([None], dtype=pl.Boolean),
            "accepts_credit_cards": pl.Series([None], dtype=pl.Boolean),
            "by_appointment_only": pl.Series([None], dtype=pl.Boolean),
            "alcohol": ["unknown"],
            "wifi": ["unknown"],
            "ambience_casual": pl.Series([None], dtype=pl.Boolean),
            "has_parking_any": pl.Series([None], dtype=pl.Boolean),
            "has_hours": [False],
            "n_days_open": pl.Series([0], dtype=pl.Int8),
            "open_weekend": [False],
            "open_late": [False],
            "weekly_open_hours": pl.Series([0.0], dtype=pl.Float32),
            "has_categories": [False],
            "n_categories": pl.Series([0], dtype=pl.Int16),
            "primary_category": ["Unknown"],
            "cat_restaurants": [False],
            "cat_food": [False],
            "cat_nightlife": [False],
            "cat_shopping": [False],
            "cat_home_services": [False],
            "cat_automotive": [False],
            "cat_beauty_spas": [False],
            "cat_health_medical": [False],
            "postal_business_density": pl.Series([1], dtype=pl.Int32),
            "postal_same_primary_cat_density": pl.Series([1], dtype=pl.Int32),
        }
    )
    users = pl.DataFrame(
        {
            "user_id": ["u1", "u2", "u3", "u4", "u5"],
            "yelping_since_ts": [datetime(2015, 1, 1, 0, 0, 0)] * 5,
        }
    )

    # Anchor = 2019-06-01 12:00:00; 90 days before = 2019-03-03 12:00:00
    t_outside = datetime(2019, 3, 2, 12, 0, 0)  # t - 91d (excluded from 90d, included in expanding)
    t_left_edge = datetime(2019, 3, 3, 12, 0, 0)  # t - 90d (included in [t - 90d, t))
    t_inside = datetime(2019, 5, 22, 12, 0, 0)  # t - 10d (included)
    t_anchor = datetime(2019, 6, 1, 12, 0, 0)  # t (excluded!)
    t_future = datetime(2019, 6, 1, 12, 0, 1)  # t + 1s (excluded!)

    reviews = pl.DataFrame(
        {
            "review_id": ["r1", "r2", "r3", "r4", "r5"],
            "user_id": ["u1", "u2", "u3", "u4", "u5"],
            "business_id": ["b1"] * 5,
            "stars": [5.0, 2.0, 4.0, 1.0, 5.0],
            "text": ["old", "edge", "recent", "anchor", "future"],
            "review_ts": [t_outside, t_left_edge, t_inside, t_anchor, t_future],
            "target_neg": pl.Series([0, 1, 0, 1, 0], dtype=pl.Int8),
        }
    )
    checkins = pl.DataFrame(
        {
            "business_id": ["b1"] * 5,
            "checkin_ts": [t_outside, t_left_edge, t_inside, t_anchor, t_future],
        }
    )
    tips = pl.DataFrame(
        {
            "user_id": ["u1", "u2", "u3", "u4", "u5"],
            "business_id": ["b1"] * 5,
            "text": ["t1", "t2", "t3", "t4", "t5"],
            "tip_ts": [t_outside, t_left_edge, t_inside, t_anchor, t_future],
        }
    )

    mod = build_point_in_time_features(
        businesses=businesses,
        reviews=reviews,
        users=users,
        tips=tips,
        checkins=checkins,
        metro_role="primary",
    )
    anchor_row = mod.filter(pl.col("review_id") == "r4").to_dicts()[0]

    assert anchor_row["biz_prior_review_count"] == 3
    assert anchor_row["biz_90d_review_count"] == 2
    assert anchor_row["biz_90d_mean_stars"] == pytest.approx(3.0)  # (2.0 + 4.0) / 2
    assert anchor_row["biz_90d_neg_rate"] == pytest.approx(0.5)

    assert anchor_row["biz_prior_checkin_count"] == 3
    assert anchor_row["biz_90d_checkin_count"] == 2

    assert anchor_row["biz_prior_tip_count"] == 3
    assert anchor_row["biz_90d_tip_count"] == 2


def test_two_sided_cold_start_and_prior_text_truncation(synthetic_raw_dir: Path) -> None:
    tables = extract_metro_tables(synthetic_raw_dir, parse_metro_spec("Philadelphia", "primary"))
    mod = build_point_in_time_features(
        businesses=tables["businesses"],
        reviews=tables["reviews"],
        users=tables["users"],
        tips=tables["tips"],
        checkins=tables["checkins"],
        metro_role="primary",
    )
    txt_capped = build_prior_text_windows(
        reviews=tables["reviews"],
        tips=tables["tips"],
        max_prior_reviews=2,
        max_prior_tips=1,
    )

    # Cold-start business (syn_biz_phl_005 on first review syn_rev_033)
    r33 = mod.filter(pl.col("review_id") == "syn_rev_033").to_dicts()[0]
    assert r33["is_cold_start_biz"] is True
    assert r33["biz_prior_review_count"] == 0
    assert r33["biz_prior_mean_stars"] is None
    assert r33["biz_history_bucket"] == "cold_0"
    assert r33["is_cold_start_user"] is False

    t33_frame = txt_capped.filter(pl.col("review_id") == "syn_rev_033")
    t33 = t33_frame.to_dicts()[0]
    assert t33["prior_review_ids"] == []
    assert t33["prior_tip_ids"] == []
    assert t33["has_prior_text"] is False
    assert t33["prior_text_total_chars"] == 0
    assert list(
        iter_prior_text_documents(
            prior_windows=t33_frame, reviews=tables["reviews"], tips=tables["tips"]
        )
    ) == [""]

    # Cold-start user (syn_usr_007 on first review syn_rev_030, then repeat on syn_rev_034)
    r30 = mod.filter(pl.col("review_id") == "syn_rev_030").to_dicts()[0]
    r34 = mod.filter(pl.col("review_id") == "syn_rev_034").to_dicts()[0]
    assert r30["is_cold_start_user"] is True
    assert r30["user_prior_review_count"] == 0
    assert r34["is_cold_start_user"] is False
    assert r34["user_prior_review_count"] == 1

    # Window truncation: syn_rev_035 on syn_biz_phl_001 has > 2 prior reviews & 2 prior tips
    t35_frame = txt_capped.filter(pl.col("review_id") == "syn_rev_035")
    t35 = t35_frame.to_dicts()[0]
    assert t35["has_prior_text"] is True
    assert t35["prior_review_text_count"] == 2
    assert t35["prior_review_ids"] == ["syn_rev_028", "syn_rev_029"]
    assert t35["prior_tip_text_count"] == 1
    assert t35["prior_text_total_chars"] > 0
    doc35 = next(
        iter_prior_text_documents(
            prior_windows=t35_frame, reviews=tables["reviews"], tips=tables["tips"]
        )
    )
    assert "sourdough" in doc35
