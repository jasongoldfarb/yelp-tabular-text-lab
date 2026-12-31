"""Canonical dataset filenames, split windows, and leakage boundaries."""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_PRIMARY_METRO = "Philadelphia"
DEFAULT_HOLDOUT_METRO = "Tampa"

DEFAULT_MAX_PRIOR_REVIEWS = 20
DEFAULT_MAX_PRIOR_TIPS = 10

NEGATIVE_STAR_THRESHOLD = 2.0

RAW_YELP_FILES: dict[str, str] = {
    "business": "yelp_academic_dataset_business.json",
    "review": "yelp_academic_dataset_review.json",
    "user": "yelp_academic_dataset_user.json",
    "tip": "yelp_academic_dataset_tip.json",
    "checkin": "yelp_academic_dataset_checkin.json",
}

# Fields explicitly banned from modeling features because they either belong to the
# target event itself or represent end-of-dataset (~2022) snapshots.
LEAKAGE_EXCLUDED_FIELDS: dict[str, tuple[str, ...]] = {
    "business": ("stars", "review_count"),
    "user": (
        "average_stars",
        "review_count",
        "useful",
        "funny",
        "cool",
        "fans",
        "elite",
        "friends",
        "compliment_hot",
        "compliment_more",
        "compliment_profile",
        "compliment_cute",
        "compliment_list",
        "compliment_note",
        "compliment_plain",
        "compliment_cool",
        "compliment_funny",
        "compliment_writer",
        "compliment_photos",
    ),
    "review": ("text", "useful", "funny", "cool"),
}

# Identifiers and free-text fields that must never appear in committed aggregate outputs.
FORBIDDEN_AGGREGATE_COLUMNS: frozenset[str] = frozenset(
    {
        "business_id",
        "user_id",
        "review_id",
        "name",
        "address",
        "text",
        "review_text",
        "tip_text",
    }
)


@dataclass(frozen=True)
class SplitWindow:
    """Inclusive-start, exclusive-end year bounds for chronological splits."""

    name: str
    start_year: int | None
    end_year_exclusive: int | None
    metro_role: str  # "primary" or "holdout"


SPLIT_BOUNDS: dict[str, SplitWindow] = {
    "warmup": SplitWindow("warmup", None, 2015, "primary"),
    "train": SplitWindow("train", 2015, 2018, "primary"),
    "val": SplitWindow("val", 2018, 2019, "primary"),
    "test_a": SplitWindow("test_a", 2019, 2020, "primary"),
    "test_b": SplitWindow("test_b", 2020, 2022, "primary"),
    "test_c_warmup": SplitWindow("test_c_warmup", None, 2019, "holdout"),
    "test_c": SplitWindow("test_c", 2019, 2020, "holdout"),
}
