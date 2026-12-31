"""Strict point-in-time (prior_date < t_anchor) feature and prior-text window engine."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import polars as pl

from yelp_lab.constants import (
    DEFAULT_MAX_PRIOR_REVIEWS,
    DEFAULT_MAX_PRIOR_TIPS,
    SPLIT_BOUNDS,
)

__all__ = [
    "DEFAULT_MAX_PRIOR_REVIEWS",
    "DEFAULT_MAX_PRIOR_TIPS",
    "MODEL_TABULAR_FEATURES",
    "PIT_DYNAMIC_MODEL_FEATURES",
    "STATIC_BUSINESS_MODEL_FEATURES",
    "TEXT_METADATA_FEATURES",
    "assign_split_expr",
    "build_point_in_time_features",
    "build_prior_text_windows",
    "iter_prior_text_documents",
]

# Static business structural features safe for cross-city transfer (no IDs, names,
# raw zip codes, city/state strings, or lat/lon coordinates).
STATIC_BUSINESS_MODEL_FEATURES: tuple[str, ...] = (
    "is_open",
    "has_attributes",
    "n_attributes_present",
    "price_range",
    "has_price_range",
    "outdoor_seating",
    "good_for_kids",
    "takeout",
    "delivery",
    "reservations",
    "accepts_credit_cards",
    "by_appointment_only",
    "alcohol",
    "wifi",
    "ambience_casual",
    "has_parking_any",
    "has_hours",
    "n_days_open",
    "open_weekend",
    "open_late",
    "weekly_open_hours",
    "has_categories",
    "n_categories",
    "primary_category",
    "cat_restaurants",
    "cat_food",
    "cat_nightlife",
    "cat_shopping",
    "cat_home_services",
    "cat_automotive",
    "cat_beauty_spas",
    "cat_health_medical",
    "postal_business_density",
    "postal_same_primary_cat_density",
)

# Strictly point-in-time dynamic features computed from events with ts < t_anchor.
PIT_DYNAMIC_MODEL_FEATURES: tuple[str, ...] = (
    "biz_prior_review_count",
    "biz_prior_mean_stars",
    "biz_prior_neg_rate",
    "biz_days_since_prev_review",
    "biz_days_since_first_review",
    "is_cold_start_biz",
    "biz_90d_review_count",
    "biz_90d_mean_stars",
    "biz_90d_neg_rate",
    "biz_prior_checkin_count",
    "biz_90d_checkin_count",
    "biz_prior_tip_count",
    "biz_90d_tip_count",
    "user_prior_review_count",
    "user_prior_mean_stars",
    "user_prior_neg_rate",
    "user_days_since_prev_review",
    "user_tenure_days",
    "is_cold_start_user",
    "review_month",
    "review_dow",
    "review_hour",
    "review_is_weekend",
)

MODEL_TABULAR_FEATURES: tuple[str, ...] = (
    STATIC_BUSINESS_MODEL_FEATURES + PIT_DYNAMIC_MODEL_FEATURES
)


def assign_split_expr(metro_role: str) -> pl.Expr:
    """Return a Polars expression assigning chronological splits by ``review_ts`` year."""
    if metro_role not in {"primary", "holdout"}:
        raise ValueError(f"Unsupported metro_role: {metro_role!r}")

    year = pl.col("review_ts").dt.year()
    windows = [w for w in SPLIT_BOUNDS.values() if w.metro_role == metro_role]

    expr: pl.Expr | None = None
    for win in windows:
        if win.start_year is None and win.end_year_exclusive is not None:
            cond = year < win.end_year_exclusive
        elif win.start_year is not None and win.end_year_exclusive is not None:
            cond = (year >= win.start_year) & (year < win.end_year_exclusive)
        elif win.start_year is not None:
            cond = year >= win.start_year
        else:
            cond = pl.lit(True)
        expr = (
            pl.when(cond).then(pl.lit(win.name))
            if expr is None
            else expr.when(cond).then(pl.lit(win.name))
        )

    if expr is None:
        raise ValueError(f"No split windows configured for metro_role={metro_role!r}")
    return expr.otherwise(pl.lit("post_study")).alias("split")


def _build_strict_expanding_review_stats(
    reviews: pl.DataFrame,
    entity_col: str,
    prefix: str,
    *,
    include_first_ts: bool = False,
) -> pl.DataFrame:
    """Compute strictly prior (ts < t_anchor) expanding review history per entity.

    Aggregating by ``(entity_col, review_ts)`` before shifting ensures that
    reviews sharing the exact same timestamp never leak into one another.
    """
    grouped = (
        reviews.group_by([entity_col, "review_ts"])
        .agg(
            pl.len().cast(pl.Int32).alias("_ts_cnt"),
            pl.col("stars").sum().cast(pl.Float64).alias("_ts_star_sum"),
            pl.col("target_neg").sum().cast(pl.Int32).alias("_ts_neg_sum"),
        )
        .sort([entity_col, "review_ts"])
    )

    exprs: list[pl.Expr] = [
        pl.col("_ts_cnt")
        .cum_sum()
        .shift(1, fill_value=0)
        .over(entity_col)
        .cast(pl.Int32)
        .alias(f"{prefix}_prior_review_count"),
        pl.col("_ts_star_sum")
        .cum_sum()
        .shift(1, fill_value=0.0)
        .over(entity_col)
        .alias("_prior_star_sum"),
        pl.col("_ts_neg_sum")
        .cum_sum()
        .shift(1, fill_value=0)
        .over(entity_col)
        .alias("_prior_neg_sum"),
        pl.col("review_ts").shift(1).over(entity_col).alias("_prev_review_ts"),
    ]
    if include_first_ts:
        exprs.append(pl.col("review_ts").first().over(entity_col).alias("_first_review_ts"))

    stats = grouped.with_columns(exprs)

    cnt_col = f"{prefix}_prior_review_count"
    derived: list[pl.Expr] = [
        pl.when(pl.col(cnt_col) > 0)
        .then(pl.col("_prior_star_sum") / pl.col(cnt_col))
        .otherwise(None)
        .cast(pl.Float64)
        .alias(f"{prefix}_prior_mean_stars"),
        pl.when(pl.col(cnt_col) > 0)
        .then(pl.col("_prior_neg_sum") / pl.col(cnt_col))
        .otherwise(None)
        .cast(pl.Float64)
        .alias(f"{prefix}_prior_neg_rate"),
        pl.when(pl.col(cnt_col) > 0)
        .then((pl.col("review_ts") - pl.col("_prev_review_ts")).dt.total_seconds() / 86400.0)
        .otherwise(None)
        .cast(pl.Float64)
        .alias(f"{prefix}_days_since_prev_review"),
        (pl.col(cnt_col) == 0).alias(f"is_cold_start_{prefix}"),
    ]
    if include_first_ts:
        derived.append(
            pl.when(pl.col(cnt_col) > 0)
            .then((pl.col("review_ts") - pl.col("_first_review_ts")).dt.total_seconds() / 86400.0)
            .otherwise(None)
            .cast(pl.Float64)
            .alias(f"{prefix}_days_since_first_review")
        )

    keep_cols = [
        entity_col,
        "review_ts",
        cnt_col,
        f"{prefix}_prior_mean_stars",
        f"{prefix}_prior_neg_rate",
        f"{prefix}_days_since_prev_review",
        f"is_cold_start_{prefix}",
    ]
    if include_first_ts:
        keep_cols.append(f"{prefix}_days_since_first_review")

    return stats.with_columns(derived).select(keep_cols)


def _build_strict_90d_business_review_stats(reviews: pl.DataFrame) -> pl.DataFrame:
    """Compute rolling 90-day strictly prior business stats over ``[t - 90d, t)``."""
    grouped = (
        reviews.group_by(["business_id", "review_ts"])
        .agg(
            pl.len().cast(pl.Int32).alias("_ts_cnt"),
            pl.col("stars").sum().cast(pl.Float64).alias("_ts_star_sum"),
            pl.col("target_neg").sum().cast(pl.Int32).alias("_ts_neg_sum"),
        )
        .sort(["business_id", "review_ts"])
    )

    return (
        grouped.rolling(
            index_column="review_ts",
            period="90d",
            closed="left",
            group_by="business_id",
        )
        .agg(
            pl.col("_ts_cnt").sum().cast(pl.Int32).alias("biz_90d_review_count"),
            pl.col("_ts_star_sum").sum().cast(pl.Float64).alias("_90d_star_sum"),
            pl.col("_ts_neg_sum").sum().cast(pl.Int32).alias("_90d_neg_sum"),
        )
        .with_columns(
            pl.col("biz_90d_review_count").fill_null(0).cast(pl.Int32),
        )
        .with_columns(
            pl.when(pl.col("biz_90d_review_count") > 0)
            .then(pl.col("_90d_star_sum") / pl.col("biz_90d_review_count"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias("biz_90d_mean_stars"),
            pl.when(pl.col("biz_90d_review_count") > 0)
            .then(pl.col("_90d_neg_sum") / pl.col("biz_90d_review_count"))
            .otherwise(None)
            .cast(pl.Float64)
            .alias("biz_90d_neg_rate"),
        )
        .select(
            [
                "business_id",
                "review_ts",
                "biz_90d_review_count",
                "biz_90d_mean_stars",
                "biz_90d_neg_rate",
            ]
        )
    )


def _build_strict_event_counts(
    anchors: pl.DataFrame,
    events: pl.DataFrame,
    event_ts_col: str,
    prefix: str,
) -> pl.DataFrame:
    """Compute strictly prior expanding and 90-day counts via backward ``join_asof``.

    For each unique ``(business_id, review_ts)`` anchor:
    - expanding count = events with ``event_ts < review_ts``
    - 90-day count = events with ``review_ts - 90d <= event_ts < review_ts``
    """
    unique_anchors = (
        anchors.select(["business_id", "review_ts"]).unique().sort(["business_id", "review_ts"])
    )
    prior_col = f"{prefix}_prior_count"
    rolling_col = f"{prefix}_90d_count"

    if events.is_empty():
        return unique_anchors.with_columns(
            pl.lit(0, dtype=pl.Int32).alias(prior_col),
            pl.lit(0, dtype=pl.Int32).alias(rolling_col),
        )

    cum_events = (
        events.group_by(["business_id", event_ts_col])
        .agg(pl.len().cast(pl.Int32).alias("_ev_cnt"))
        .sort(["business_id", event_ts_col])
        .with_columns(
            pl.col("_ev_cnt").cum_sum().over("business_id").cast(pl.Int32).alias("_cum_cnt")
        )
        .select(["business_id", event_ts_col, "_cum_cnt"])
    )

    at_anchor = (
        unique_anchors.sort(["business_id", "review_ts"])
        .join_asof(
            cum_events,
            left_on="review_ts",
            right_on=event_ts_col,
            by="business_id",
            strategy="backward",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .with_columns(pl.col("_cum_cnt").fill_null(0).cast(pl.Int32).alias(prior_col))
        .select(["business_id", "review_ts", prior_col])
    )

    lookback = (
        unique_anchors.with_columns(
            (pl.col("review_ts") - timedelta(days=90)).alias("_window_start")
        )
        .sort(["business_id", "_window_start"])
        .join_asof(
            cum_events,
            left_on="_window_start",
            right_on=event_ts_col,
            by="business_id",
            strategy="backward",
            allow_exact_matches=False,
            check_sortedness=False,
        )
        .with_columns(pl.col("_cum_cnt").fill_null(0).cast(pl.Int32).alias("_before_window_cnt"))
        .select(["business_id", "review_ts", "_before_window_cnt"])
    )

    return (
        at_anchor.join(lookback, on=["business_id", "review_ts"], how="left")
        .with_columns(
            (pl.col(prior_col) - pl.col("_before_window_cnt")).cast(pl.Int32).alias(rolling_col)
        )
        .select(["business_id", "review_ts", prior_col, rolling_col])
    )


def build_point_in_time_features(
    *,
    businesses: pl.DataFrame,
    reviews: pl.DataFrame,
    users: pl.DataFrame,
    tips: pl.DataFrame,
    checkins: pl.DataFrame,
    metro_role: str = "primary",
) -> pl.DataFrame:
    """Build a 1-row-per-review point-in-time modeling table with zero future leakage.

    Drops the current review's ``text`` and raw ``stars`` from the feature columns
    (retaining ``target_neg`` as the binary label ``stars <= 2``).
    """
    base = reviews.select(["review_id", "business_id", "user_id", "review_ts", "target_neg"]).sort(
        ["business_id", "review_ts", "review_id"]
    )

    biz_exp = _build_strict_expanding_review_stats(
        reviews, entity_col="business_id", prefix="biz", include_first_ts=True
    )
    biz_90d = _build_strict_90d_business_review_stats(reviews)
    user_exp = _build_strict_expanding_review_stats(
        reviews, entity_col="user_id", prefix="user", include_first_ts=False
    )

    checkin_counts = _build_strict_event_counts(
        base, checkins, event_ts_col="checkin_ts", prefix="_chk"
    ).rename(
        {
            "_chk_prior_count": "biz_prior_checkin_count",
            "_chk_90d_count": "biz_90d_checkin_count",
        }
    )
    tip_counts = _build_strict_event_counts(
        base, tips, event_ts_col="tip_ts", prefix="_tip"
    ).rename(
        {
            "_tip_prior_count": "biz_prior_tip_count",
            "_tip_90d_count": "biz_90d_tip_count",
        }
    )

    static_cols = ["business_id", *STATIC_BUSINESS_MODEL_FEATURES]
    biz_static = businesses.select(static_cols)
    user_static = users.select(["user_id", "yelping_since_ts"])

    out = (
        base.join(biz_static, on="business_id", how="left")
        .join(biz_exp, on=["business_id", "review_ts"], how="left")
        .join(biz_90d, on=["business_id", "review_ts"], how="left")
        .join(checkin_counts, on=["business_id", "review_ts"], how="left")
        .join(tip_counts, on=["business_id", "review_ts"], how="left")
        .join(user_exp, on=["user_id", "review_ts"], how="left")
        .join(user_static, on="user_id", how="left")
        .with_columns(
            assign_split_expr(metro_role),
            pl.when(pl.col("yelping_since_ts").is_not_null())
            .then(
                (
                    (pl.col("review_ts") - pl.col("yelping_since_ts")).dt.total_seconds() / 86400.0
                ).clip(lower_bound=0.0)
            )
            .otherwise(None)
            .cast(pl.Float64)
            .alias("user_tenure_days"),
            pl.col("review_ts").dt.month().cast(pl.Int8).alias("review_month"),
            pl.col("review_ts").dt.weekday().cast(pl.Int8).alias("review_dow"),
            pl.col("review_ts").dt.hour().cast(pl.Int8).alias("review_hour"),
            (pl.col("review_ts").dt.weekday() >= 6).alias("review_is_weekend"),
            pl.when(pl.col("biz_prior_review_count") == 0)
            .then(pl.lit("cold_0"))
            .when(pl.col("biz_prior_review_count") < 10)
            .then(pl.lit("low_1_9"))
            .otherwise(pl.lit("established_10_plus"))
            .alias("biz_history_bucket"),
        )
        .drop("yelping_since_ts")
    )

    ordered_cols = [
        "review_id",
        "business_id",
        "user_id",
        "review_ts",
        "split",
        "target_neg",
        "biz_history_bucket",
        *MODEL_TABULAR_FEATURES,
    ]
    return out.select(ordered_cols).sort(["review_ts", "review_id"])


TEXT_METADATA_FEATURES: tuple[str, ...] = (
    "has_prior_text",
    "prior_review_text_count",
    "prior_tip_text_count",
    "prior_text_total_chars",
    "prior_text_total_words",
    "prior_text_mean_chars",
    "prior_text_mean_words",
    "prior_text_caps_ratio",
    "prior_text_excl_ratio",
)


def _compute_text_scalar_stats(text: str) -> tuple[int, int, int, int, int]:
    """Return ``(n_chars, n_words, n_upper, n_alpha, n_excl)`` for one document."""
    n_chars = len(text)
    if n_chars == 0:
        return (0, 0, 0, 0, 0)
    n_words = len(text.split())
    n_upper = sum(1 for ch in text if ch.isupper())
    n_alpha = sum(1 for ch in text if ch.isalpha())
    n_excl = text.count("!")
    return (n_chars, n_words, n_upper, n_alpha, n_excl)


def build_prior_text_windows(
    *,
    reviews: pl.DataFrame,
    tips: pl.DataFrame,
    max_prior_reviews: int = DEFAULT_MAX_PRIOR_REVIEWS,
    max_prior_tips: int = DEFAULT_MAX_PRIOR_TIPS,
) -> pl.DataFrame:
    """Collect strictly prior (``ts < t_anchor``) business text ID pointers & metadata stats.

    Stores compact ID pointers (``prior_review_ids``, ``prior_tip_ids``) plus zero-NLP
    Tier-1 text metadata stats rather than duplicating full review text per row. Reviews
    sharing an exact timestamp are processed as a batch before any are appended to the
    sliding buffer, preserving strict ``prior_ts < t_anchor``.
    """
    schema: dict[str, pl.DataType] = {
        "review_id": pl.String,
        "business_id": pl.String,
        "review_ts": pl.Datetime("us"),
        "prior_review_ids": pl.List(pl.String),
        "prior_tip_ids": pl.List(pl.String),
        "has_prior_text": pl.Boolean,
        "prior_review_text_count": pl.Int32,
        "prior_tip_text_count": pl.Int32,
        "prior_text_total_chars": pl.Int32,
        "prior_text_total_words": pl.Int32,
        "prior_text_mean_chars": pl.Float32,
        "prior_text_mean_words": pl.Float32,
        "prior_text_caps_ratio": pl.Float32,
        "prior_text_excl_ratio": pl.Float32,
    }
    if reviews.is_empty():
        return pl.DataFrame(schema=schema)

    sorted_reviews = reviews.select(["review_id", "business_id", "review_ts", "text"]).sort(
        ["business_id", "review_ts", "review_id"]
    )

    tips_by_biz: dict[str, list[tuple[object, str, tuple[int, int, int, int, int]]]] = {}
    if not tips.is_empty():
        tips_with_id = (
            tips
            if "tip_id" in tips.columns
            else tips.with_columns(
                pl.concat_str(
                    [
                        pl.col("business_id"),
                        pl.col("user_id"),
                        pl.col("tip_ts").dt.to_string("%Y-%m-%d %H:%M:%S"),
                        pl.col("text").fill_null(""),
                    ],
                    separator="\x1f",
                )
                .hash(seed=42)
                .cast(pl.String)
                .alias("tip_id")
            )
        )
        sorted_tips = tips_with_id.select(["business_id", "tip_ts", "tip_id", "text"]).sort(
            ["business_id", "tip_ts", "tip_id"]
        )
        for biz_id, tip_ts, tip_id, text in sorted_tips.iter_rows():
            cleaned = (text or "").strip()
            if cleaned:
                tips_by_biz.setdefault(biz_id, []).append(
                    (tip_ts, tip_id, _compute_text_scalar_stats(cleaned))
                )

    out_rows: list[tuple[Any, ...]] = []
    review_iter = sorted_reviews.iter_rows()

    current_biz: str | None = None
    prior_rev_buf: deque[tuple[str, tuple[int, int, int, int, int]]] = deque(
        maxlen=max_prior_reviews
    )
    prior_tip_buf: deque[tuple[str, tuple[int, int, int, int, int]]] = deque(maxlen=max_prior_tips)
    biz_tips: list[tuple[object, str, tuple[int, int, int, int, int]]] = []
    tip_idx = 0

    pending_ts: object = None
    pending_batch: list[tuple[str, str, object, str]] = []

    def _flush_batch() -> None:
        nonlocal tip_idx
        if not pending_batch:
            return
        anchor_ts = pending_ts
        while tip_idx < len(biz_tips) and biz_tips[tip_idx][0] < anchor_ts:
            _, t_id, t_stats = biz_tips[tip_idx]
            prior_tip_buf.append((t_id, t_stats))
            tip_idx += 1

        prior_rev_ids = [rid for rid, _ in prior_rev_buf]
        prior_tip_ids = [tid for tid, _ in prior_tip_buf]

        n_rev_docs = sum(1 for _, st in prior_rev_buf if st[0] > 0)
        n_tip_docs = len(prior_tip_buf)
        total_docs = n_rev_docs + n_tip_docs

        total_chars = 0
        total_words = 0
        total_upper = 0
        total_alpha = 0
        total_excl = 0
        for _, (nc, nw, nu, na, ne) in prior_rev_buf:
            total_chars += nc
            total_words += nw
            total_upper += nu
            total_alpha += na
            total_excl += ne
        for _, (nc, nw, nu, na, ne) in prior_tip_buf:
            total_chars += nc
            total_words += nw
            total_upper += nu
            total_alpha += na
            total_excl += ne

        has_prior_text = total_docs > 0
        mean_chars = (total_chars / total_docs) if total_docs > 0 else None
        mean_words = (total_words / total_docs) if total_docs > 0 else None
        caps_ratio = (total_upper / total_alpha) if total_alpha > 0 else None
        excl_ratio = (total_excl / total_chars) if total_chars > 0 else None

        for rid, bid, ts, _ in pending_batch:
            out_rows.append(
                (
                    rid,
                    bid,
                    ts,
                    prior_rev_ids,
                    prior_tip_ids,
                    has_prior_text,
                    n_rev_docs,
                    n_tip_docs,
                    total_chars,
                    total_words,
                    mean_chars,
                    mean_words,
                    caps_ratio,
                    excl_ratio,
                )
            )

        for rid, _, _, txt in pending_batch:
            cleaned = (txt or "").strip()
            prior_rev_buf.append((rid, _compute_text_scalar_stats(cleaned)))

    for rid, bid, ts, txt in review_iter:
        if bid != current_biz:
            _flush_batch()
            pending_batch = []
            current_biz = bid
            prior_rev_buf = deque(maxlen=max_prior_reviews)
            prior_tip_buf = deque(maxlen=max_prior_tips)
            biz_tips = tips_by_biz.get(bid, [])
            tip_idx = 0
            pending_ts = ts
            pending_batch.append((rid, bid, ts, txt))
        elif ts == pending_ts:
            pending_batch.append((rid, bid, ts, txt))
        else:
            _flush_batch()
            pending_batch = [(rid, bid, ts, txt)]
            pending_ts = ts

    _flush_batch()

    return pl.DataFrame(out_rows, schema=schema, orient="row").sort(["review_ts", "review_id"])


def iter_prior_text_documents(
    *,
    prior_windows: pl.DataFrame,
    reviews: pl.DataFrame,
    tips: pl.DataFrame | None = None,
    include_tips: bool = True,
) -> Iterator[str]:
    """Stream concatenated strictly-prior text documents on demand without RAM duplication."""
    rev_lookup: dict[str, str] = {
        rid: (txt or "").strip()
        for rid, txt in reviews.select(["review_id", "text"]).iter_rows()
        if txt and txt.strip()
    }
    tip_lookup: dict[str, str] = {}
    if include_tips and tips is not None and not tips.is_empty():
        tip_lookup = {
            tid: (txt or "").strip()
            for tid, txt in tips.select(["tip_id", "text"]).iter_rows()
            if txt and txt.strip()
        }

    for prior_rev_ids, prior_tip_ids in prior_windows.select(
        ["prior_review_ids", "prior_tip_ids"]
    ).iter_rows():
        parts = [rev_lookup[rid] for rid in prior_rev_ids if rid in rev_lookup]
        if include_tips and prior_tip_ids:
            parts.extend(tip_lookup[tid] for tid in prior_tip_ids if tid in tip_lookup)
        yield "\n".join(parts)
