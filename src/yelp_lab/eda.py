"""Part 1 aggregate-only EDA and raw-table profiling exporter.

Generates frozen aggregate CSVs (zero business names, zero IDs, zero raw text)
from the 5 raw Yelp JSON files and the local Philadelphia + Holdout Metro
parquet tables produced by ``yelp-lab build``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

from yelp_lab.build import parse_metro_spec, resolve_metro_specs
from yelp_lab.constants import RAW_YELP_FILES


def profile_raw_yelp_tables(raw_dir: Path) -> pl.DataFrame:
    """Profile all 5 raw Yelp NDJSON tables (row counts, columns, date spans, file sizes)."""
    rows: list[dict[str, Any]] = []

    # 1. business.json
    biz_path = raw_dir / RAW_YELP_FILES["business"]
    biz_count = 0
    biz_cols = 0
    biz_null_attrs = 0
    biz_null_hours = 0
    biz_null_cats = 0
    with biz_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if biz_count == 0:
                biz_cols = len(rec)
            biz_count += 1
            if not rec.get("attributes"):
                biz_null_attrs += 1
            if not rec.get("hours"):
                biz_null_hours += 1
            if not rec.get("categories"):
                biz_null_cats += 1
    rows.append(
        {
            "table": "business",
            "filename": RAW_YELP_FILES["business"],
            "file_size_mb": round(biz_path.stat().st_size / (1024 * 1024), 2),
            "row_count": biz_count,
            "column_count": biz_cols,
            "join_key": "business_id",
            "cardinality_to_review": "1:N (business -> reviews)",
            "min_date": None,
            "max_date": None,
            "excluded_leakage_fields": "stars, review_count",
            "key_quirk": (
                f"Nested attributes ({biz_null_attrs / max(biz_count, 1):.1%} empty), "
                f"hours ({biz_null_hours / max(biz_count, 1):.1%} empty), "
                f"categories ({biz_null_cats / max(biz_count, 1):.1%} empty)"
            ),
        }
    )

    # 2. review.json
    rev_path = raw_dir / RAW_YELP_FILES["review"]
    with rev_path.open("r", encoding="utf-8") as handle:
        rev_cols = len(json.loads(handle.readline()))
    rev_stats = (
        pl.scan_ndjson(
            rev_path,
            schema={"date": pl.String, "stars": pl.Float64},
            low_memory=True,
        )
        .select(
            pl.len().alias("n"),
            pl.col("date").min().alias("min_d"),
            pl.col("date").max().alias("max_d"),
            (pl.col("stars") <= 2.0).mean().alias("neg_rate"),
        )
        .collect()
        .to_dicts()[0]
    )
    rows.append(
        {
            "table": "review",
            "filename": RAW_YELP_FILES["review"],
            "file_size_mb": round(rev_path.stat().st_size / (1024 * 1024), 2),
            "row_count": int(rev_stats["n"]),
            "column_count": rev_cols,
            "join_key": "review_id (anchor; FK business_id, user_id)",
            "cardinality_to_review": "1:1 (modeling grain)",
            "min_date": str(rev_stats["min_d"])[:10],
            "max_date": str(rev_stats["max_d"])[:10],
            "excluded_leakage_fields": "text (current), useful, funny, cool",
            "key_quirk": (
                f"Anchor event table; global stars<=2 rate = {rev_stats['neg_rate']:.1%}; "
                "prior text only (ts < t_anchor)"
            ),
        }
    )

    # 3. user.json
    usr_path = raw_dir / RAW_YELP_FILES["user"]
    with usr_path.open("r", encoding="utf-8") as handle:
        usr_cols = len(json.loads(handle.readline()))
    usr_stats = (
        pl.scan_ndjson(
            usr_path,
            schema={"user_id": pl.String, "yelping_since": pl.String},
            low_memory=True,
        )
        .select(
            pl.len().alias("n"),
            pl.col("yelping_since").min().alias("min_d"),
            pl.col("yelping_since").max().alias("max_d"),
        )
        .collect()
        .to_dicts()[0]
    )
    rows.append(
        {
            "table": "user",
            "filename": RAW_YELP_FILES["user"],
            "file_size_mb": round(usr_path.stat().st_size / (1024 * 1024), 2),
            "row_count": int(usr_stats["n"]),
            "column_count": usr_cols,
            "join_key": "user_id",
            "cardinality_to_review": "1:N (user -> reviews)",
            "min_date": str(usr_stats["min_d"])[:10],
            "max_date": str(usr_stats["max_d"])[:10],
            "excluded_leakage_fields": (
                "average_stars, review_count, friends, elite, votes, compliments"
            ),
            "key_quirk": (
                "Only yelping_since is safe at t_anchor; static averages/counts leak ~2022 state"
            ),
        }
    )

    # 4. tip.json
    tip_path = raw_dir / RAW_YELP_FILES["tip"]
    with tip_path.open("r", encoding="utf-8") as handle:
        tip_cols = len(json.loads(handle.readline()))
    tip_stats = (
        pl.scan_ndjson(
            tip_path,
            schema={"date": pl.String},
            low_memory=True,
        )
        .select(
            pl.len().alias("n"),
            pl.col("date").min().alias("min_d"),
            pl.col("date").max().alias("max_d"),
        )
        .collect()
        .to_dicts()[0]
    )
    rows.append(
        {
            "table": "tip",
            "filename": RAW_YELP_FILES["tip"],
            "file_size_mb": round(tip_path.stat().st_size / (1024 * 1024), 2),
            "row_count": int(tip_stats["n"]),
            "column_count": tip_cols,
            "join_key": "business_id + tip_ts < review_ts",
            "cardinality_to_review": "M:N -> aggregated strictly prior via join_asof",
            "min_date": str(tip_stats["min_d"])[:10],
            "max_date": str(tip_stats["max_d"])[:10],
            "excluded_leakage_fields": "compliment_count",
            "key_quirk": (
                "Short customer tips; must be aggregated strictly before t_anchor to avoid fan-out"
            ),
        }
    )

    # 5. checkin.json
    chk_path = raw_dir / RAW_YELP_FILES["checkin"]
    with chk_path.open("r", encoding="utf-8") as handle:
        chk_cols = len(json.loads(handle.readline()))
    chk_stats = (
        pl.scan_ndjson(
            chk_path,
            schema={"business_id": pl.String, "date": pl.String},
            low_memory=True,
        )
        .select(
            pl.len().alias("n_biz"),
            (pl.col("date").str.count_matches(",") + 1).sum().alias("n_events"),
        )
        .collect()
        .to_dicts()[0]
    )
    rows.append(
        {
            "table": "checkin",
            "filename": RAW_YELP_FILES["checkin"],
            "file_size_mb": round(chk_path.stat().st_size / (1024 * 1024), 2),
            "row_count": int(chk_stats["n_biz"]),
            "column_count": chk_cols,
            "join_key": "business_id + checkin_ts < review_ts",
            "cardinality_to_review": "1 row/business -> exploded events -> join_asof",
            "min_date": None,
            "max_date": None,
            "excluded_leakage_fields": "none (timestamps filtered strictly < t_anchor)",
            "key_quirk": (
                f"Comma-separated timestamp string (~{int(chk_stats['n_events']):,} total events); "
                "must explode before point-in-time counts"
            ),
        }
    )

    return pl.DataFrame(rows)


def compute_nested_field_coverage(
    phl_biz: pl.DataFrame,
    holdout_biz: pl.DataFrame,
    primary_label: str,
    holdout_label: str,
) -> pl.DataFrame:
    """Aggregate nested attribute/hours/category coverage rates across both metros."""
    checks: tuple[tuple[str, pl.Expr], ...] = (
        ("has_attributes", pl.col("has_attributes")),
        ("has_price_range", pl.col("has_price_range")),
        ("has_hours", pl.col("has_hours")),
        ("has_categories", pl.col("has_categories")),
        ("open_weekend", pl.col("open_weekend")),
        ("open_late", pl.col("open_late")),
        ("outdoor_seating_known", pl.col("outdoor_seating").is_not_null()),
        ("delivery_known", pl.col("delivery").is_not_null()),
        ("takeout_known", pl.col("takeout").is_not_null()),
        ("alcohol_known", pl.col("alcohol") != "unknown"),
        ("wifi_known", pl.col("wifi") != "unknown"),
        ("ambience_casual_known", pl.col("ambience_casual").is_not_null()),
        ("has_parking_any_known", pl.col("has_parking_any").is_not_null()),
    )

    out_rows: list[dict[str, Any]] = []
    for metro_label, df in ((primary_label, phl_biz), (holdout_label, holdout_biz)):
        n_biz = df.height
        for field_name, expr in checks:
            present = int(df.select(expr.sum()).item() or 0)
            rate = present / n_biz if n_biz > 0 else 0.0
            out_rows.append(
                {
                    "metro": metro_label,
                    "field": field_name,
                    "n_businesses": n_biz,
                    "n_present": present,
                    "coverage_rate": round(rate, 4),
                    "missing_rate": round(1.0 - rate, 4),
                }
            )
    return pl.DataFrame(out_rows)


def compute_yearly_trends(
    phl_df: pl.DataFrame,
    holdout_df: pl.DataFrame,
    primary_label: str,
    holdout_label: str,
) -> pl.DataFrame:
    """Compute yearly base-rate, cold-start, and prior-text coverage trends."""
    frames: list[pl.DataFrame] = []
    for metro_label, df in ((primary_label, phl_df), (holdout_label, holdout_df)):
        yearly = (
            df.with_columns(pl.col("review_ts").dt.year().alias("year"))
            .filter(pl.col("year") <= 2021)
            .group_by("year")
            .agg(
                pl.len().alias("n_reviews"),
                pl.col("target_neg").mean().round(4).alias("neg_rate"),
                pl.col("is_cold_start_biz").mean().round(4).alias("cold_biz_rate"),
                (pl.col("biz_history_bucket") == "low_1_9")
                .mean()
                .round(4)
                .alias("low_history_biz_rate"),
                (pl.col("biz_history_bucket") == "established_10_plus")
                .mean()
                .round(4)
                .alias("established_biz_rate"),
                pl.col("is_cold_start_user").mean().round(4).alias("cold_user_rate"),
                pl.col("has_prior_text").mean().round(4).alias("has_prior_text_rate"),
                pl.col("biz_prior_review_count")
                .median()
                .round(1)
                .alias("median_biz_prior_reviews"),
                pl.col("prior_text_total_words")
                .median()
                .round(1)
                .alias("median_prior_window_words"),
                pl.col("prior_text_mean_words").median().round(1).alias("median_review_words"),
            )
            .with_columns(pl.lit(metro_label).alias("metro"))
            .select(
                [
                    "metro",
                    "year",
                    "n_reviews",
                    "neg_rate",
                    "cold_biz_rate",
                    "low_history_biz_rate",
                    "established_biz_rate",
                    "cold_user_rate",
                    "has_prior_text_rate",
                    "median_biz_prior_reviews",
                    "median_prior_window_words",
                    "median_review_words",
                ]
            )
            .sort("year")
        )
        frames.append(yearly)
    return pl.concat(frames)


def compute_split_summary(
    phl_df: pl.DataFrame,
    holdout_df: pl.DataFrame,
    primary_label: str,
    holdout_label: str,
) -> pl.DataFrame:
    """Compute split-level summary across primary and holdout splits."""
    split_order = {
        "warmup": 1,
        "train": 2,
        "val": 3,
        "test_a": 4,
        "test_b": 5,
        "post_study": 6,
        "test_c_warmup": 7,
        "test_c": 8,
    }
    frames: list[pl.DataFrame] = []
    for metro_label, df in ((primary_label, phl_df), (holdout_label, holdout_df)):
        summary = (
            df.group_by("split")
            .agg(
                pl.len().alias("n_reviews"),
                pl.col("business_id").n_unique().alias("n_unique_businesses"),
                pl.col("user_id").n_unique().alias("n_unique_users"),
                pl.col("target_neg").mean().round(4).alias("neg_rate"),
                pl.col("is_cold_start_biz").mean().round(4).alias("cold_biz_rate"),
                pl.col("is_cold_start_user").mean().round(4).alias("cold_user_rate"),
                pl.col("has_prior_text").mean().round(4).alias("has_prior_text_rate"),
                pl.col("prior_review_text_count")
                .mean()
                .round(2)
                .alias("mean_prior_reviews_in_window"),
                pl.col("prior_tip_text_count").mean().round(2).alias("mean_prior_tips_in_window"),
            )
            .with_columns(
                pl.lit(metro_label).alias("metro"),
                pl.col("split").replace_strict(split_order, default=99).alias("_ord"),
            )
            .sort("_ord")
            .drop("_ord")
            .select(
                [
                    "metro",
                    "split",
                    "n_reviews",
                    "n_unique_businesses",
                    "n_unique_users",
                    "neg_rate",
                    "cold_biz_rate",
                    "cold_user_rate",
                    "has_prior_text_rate",
                    "mean_prior_reviews_in_window",
                    "mean_prior_tips_in_window",
                ]
            )
        )
        frames.append(summary)
    return pl.concat(frames)


def compute_category_and_price_breakdown(
    phl_df: pl.DataFrame,
    holdout_df: pl.DataFrame,
    primary_label: str,
    holdout_label: str,
) -> pl.DataFrame:
    """Compute aggregate negative-experience rates by broad category and price tier."""
    phl_study = phl_df.filter(pl.col("split").is_in(["train", "val", "test_a", "test_b"]))
    tpa_study = holdout_df.filter(pl.col("split") == "test_c")

    category_specs = (
        ("Restaurants", "cat_restaurants"),
        ("Food", "cat_food"),
        ("Nightlife", "cat_nightlife"),
        ("Shopping", "cat_shopping"),
        ("Beauty & Spas", "cat_beauty_spas"),
        ("Home Services", "cat_home_services"),
        ("Automotive", "cat_automotive"),
        ("Health & Medical", "cat_health_medical"),
    )

    rows: list[dict[str, Any]] = []
    for metro_label, scope_label, df in (
        (primary_label, "2015-2021", phl_study),
        (holdout_label, "2019 (Test C)", tpa_study),
    ):
        total = df.height
        if total == 0:
            continue
        for cat_label, col in category_specs:
            sub = df.filter(pl.col(col))
            n = sub.height
            if n == 0:
                continue
            rows.append(
                {
                    "metro": metro_label,
                    "window": scope_label,
                    "dimension": "category",
                    "bucket": cat_label,
                    "n_reviews": n,
                    "share_of_window": round(n / total, 4),
                    "neg_rate": round(float(sub["target_neg"].mean()), 4),
                    "has_prior_text_rate": round(float(sub["has_prior_text"].mean()), 4),
                    "missing_price_rate": round(1.0 - float(sub["has_price_range"].mean()), 4),
                }
            )

        price_df = (
            df.with_columns(
                pl.col("price_range")
                .replace_strict({1: "$", 2: "$$", 3: "$$$", 4: "$$$$"}, default="Missing")
                .fill_null("Missing")
                .alias("price_bucket")
            )
            .group_by("price_bucket")
            .agg(
                pl.len().alias("n_reviews"),
                pl.col("target_neg").mean().round(4).alias("neg_rate"),
                pl.col("has_prior_text").mean().round(4).alias("has_prior_text_rate"),
            )
            .sort("price_bucket")
        )
        for rec in price_df.to_dicts():
            rows.append(
                {
                    "metro": metro_label,
                    "window": scope_label,
                    "dimension": "price_range",
                    "bucket": rec["price_bucket"],
                    "n_reviews": int(rec["n_reviews"]),
                    "share_of_window": round(int(rec["n_reviews"]) / total, 4),
                    "neg_rate": float(rec["neg_rate"]),
                    "has_prior_text_rate": float(rec["has_prior_text_rate"]),
                    "missing_price_rate": 1.0 if rec["price_bucket"] == "Missing" else 0.0,
                }
            )

    return pl.DataFrame(rows)


def compute_cold_start_matrix(
    phl_df: pl.DataFrame,
    holdout_df: pl.DataFrame,
    primary_label: str,
    holdout_label: str,
) -> pl.DataFrame:
    """Compute the 2-sided cold-start matrix (business history bucket x user cold start)."""
    phl_study = phl_df.filter(pl.col("split").is_in(["train", "val", "test_a", "test_b"]))
    tpa_study = holdout_df.filter(pl.col("split") == "test_c")

    frames: list[pl.DataFrame] = []
    for metro_label, scope_label, df in (
        (primary_label, "2015-2021", phl_study),
        (holdout_label, "2019 (Test C)", tpa_study),
    ):
        total = max(df.height, 1)
        mat = (
            df.with_columns(
                pl.when(pl.col("is_cold_start_user"))
                .then(pl.lit("cold_user_0"))
                .otherwise(pl.lit("repeat_user_1_plus"))
                .alias("user_history_bucket")
            )
            .group_by(["biz_history_bucket", "user_history_bucket"])
            .agg(
                pl.len().alias("n_reviews"),
                (pl.len() / total).round(4).alias("share_of_window"),
                pl.col("target_neg").mean().round(4).alias("neg_rate"),
                pl.col("has_prior_text").mean().round(4).alias("has_prior_text_rate"),
            )
            .with_columns(
                pl.lit(metro_label).alias("metro"),
                pl.lit(scope_label).alias("window"),
            )
            .select(
                [
                    "metro",
                    "window",
                    "biz_history_bucket",
                    "user_history_bucket",
                    "n_reviews",
                    "share_of_window",
                    "neg_rate",
                    "has_prior_text_rate",
                ]
            )
            .sort(["biz_history_bucket", "user_history_bucket"])
        )
        frames.append(mat)
    return pl.concat(frames)


def compute_snapshot_vs_pit_divergence(
    raw_dir: Path,
    primary_metro: str,
    phl_mod: pl.DataFrame,
) -> pl.DataFrame:
    """Quantify aggregate divergence between static ~2022 business.stars and PIT history.

    Returns strictly aggregate yearly statistics (zero business IDs or names) showing
    how many future reviews and how much rating drift are baked into static snapshots.
    """
    spec = parse_metro_spec(primary_metro, role="primary")
    target_city = spec.city.strip().lower()
    target_state = spec.state.strip().upper() if spec.state else None

    snap_rows: list[tuple[str, float, int]] = []
    biz_path = raw_dir / RAW_YELP_FILES["business"]
    with biz_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if str(rec.get("city") or "").strip().lower() != target_city:
                continue
            if (
                target_state is not None
                and str(rec.get("state") or "").strip().upper() != target_state
            ):
                continue
            snap_rows.append(
                (
                    str(rec["business_id"]),
                    float(rec["stars"]),
                    int(rec["review_count"]),
                )
            )

    snap_df = pl.DataFrame(
        snap_rows,
        schema={
            "business_id": pl.String,
            "snapshot_stars": pl.Float64,
            "snapshot_review_count": pl.Int32,
        },
        orient="row",
    )

    joined = (
        phl_mod.select(
            [
                "business_id",
                "review_ts",
                "split",
                "target_neg",
                "biz_prior_review_count",
                "biz_prior_mean_stars",
            ]
        )
        .join(snap_df, on="business_id", how="inner")
        .with_columns(
            pl.col("review_ts").dt.year().alias("year"),
            (pl.col("snapshot_stars") - pl.col("biz_prior_mean_stars"))
            .abs()
            .alias("abs_star_diff"),
            (pl.col("snapshot_review_count") - pl.col("biz_prior_review_count"))
            .clip(lower_bound=0)
            .alias("future_review_leak_count"),
        )
        .filter(pl.col("year") <= 2021)
    )

    return (
        joined.group_by("year")
        .agg(
            pl.len().alias("n_reviews"),
            pl.col("abs_star_diff").mean().round(4).alias("mae_snapshot_vs_pit_stars"),
            pl.col("future_review_leak_count")
            .median()
            .round(1)
            .alias("median_future_reviews_leaked"),
            pl.corr("snapshot_stars", "target_neg").round(4).alias("corr_snapshot_stars_with_neg"),
            pl.corr("biz_prior_mean_stars", "target_neg").round(4).alias("corr_pit_stars_with_neg"),
        )
        .sort("year")
    )


def run_part1_eda(
    *,
    raw_dir: Path,
    data_dir: Path,
    out_dir: Path,
    primary_metro: str | None = None,
    holdout_metro: str | None = None,
) -> dict[str, Path]:
    """Generate all Part 1 frozen aggregate-only CSVs into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    primary_spec, holdout_spec = resolve_metro_specs(data_dir, primary_metro, holdout_metro)
    primary_metro_spec_str = (
        f"{primary_spec.city}, {primary_spec.state}" if primary_spec.state else primary_spec.city
    )

    phl_dir = data_dir / primary_spec.slug
    tpa_dir = data_dir / holdout_spec.slug

    phl_biz = pl.read_parquet(phl_dir / "businesses.parquet")
    tpa_biz = pl.read_parquet(tpa_dir / "businesses.parquet")
    phl_mod = pl.read_parquet(phl_dir / "modeling_features.parquet")
    tpa_mod = pl.read_parquet(tpa_dir / "modeling_features.parquet")
    phl_txt = pl.read_parquet(phl_dir / "prior_texts.parquet").drop(["business_id", "review_ts"])
    tpa_txt = pl.read_parquet(tpa_dir / "prior_texts.parquet").drop(["business_id", "review_ts"])

    phl_joined = phl_mod.join(phl_txt, on="review_id", how="left")
    tpa_joined = tpa_mod.join(tpa_txt, on="review_id", how="left")

    primary_label = primary_spec.city
    holdout_label = holdout_spec.city

    outputs: dict[str, pl.DataFrame] = {
        "raw_table_profile.csv": profile_raw_yelp_tables(raw_dir),
        "nested_field_missingness.csv": compute_nested_field_coverage(
            phl_biz, tpa_biz, primary_label, holdout_label
        ),
        "yearly_base_rate_and_cold_start.csv": compute_yearly_trends(
            phl_joined, tpa_joined, primary_label, holdout_label
        ),
        "split_summary.csv": compute_split_summary(
            phl_joined, tpa_joined, primary_label, holdout_label
        ),
        "category_and_price_breakdown.csv": compute_category_and_price_breakdown(
            phl_joined, tpa_joined, primary_label, holdout_label
        ),
        "cold_start_2x2_matrix.csv": compute_cold_start_matrix(
            phl_joined, tpa_joined, primary_label, holdout_label
        ),
        "snapshot_vs_pit_divergence.csv": compute_snapshot_vs_pit_divergence(
            raw_dir, primary_metro_spec_str, phl_mod
        ),
    }

    written: dict[str, Path] = {}
    for filename, frame in outputs.items():
        dest = out_dir / filename
        frame.write_csv(dest)
        written[filename] = dest
    return written
