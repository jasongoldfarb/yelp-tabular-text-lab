"""Streaming Polars metro extractor and nested JSON parser for the Yelp Open Dataset."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from yelp_lab.constants import (
    DEFAULT_HOLDOUT_METRO,
    DEFAULT_PRIMARY_METRO,
    NEGATIVE_STAR_THRESHOLD,
    RAW_YELP_FILES,
)
from yelp_lab.point_in_time import (
    DEFAULT_MAX_PRIOR_REVIEWS,
    DEFAULT_MAX_PRIOR_TIPS,
    build_point_in_time_features,
    build_prior_text_windows,
)

# Explicit subset schemas for large flat NDJSON tables so Polars streams at native
# speed and physically drops end-of-dataset leakage columns (useful/funny/cool,
# user snapshot stats, massive friends strings, tip compliment_count).
REVIEW_RAW_SCHEMA: dict[str, pl.DataType] = {
    "review_id": pl.String,
    "user_id": pl.String,
    "business_id": pl.String,
    "stars": pl.Float64,
    "date": pl.String,
    "text": pl.String,
}

USER_RAW_SCHEMA: dict[str, pl.DataType] = {
    "user_id": pl.String,
    "yelping_since": pl.String,
}

TIP_RAW_SCHEMA: dict[str, pl.DataType] = {
    "user_id": pl.String,
    "business_id": pl.String,
    "text": pl.String,
    "date": pl.String,
}

CHECKIN_RAW_SCHEMA: dict[str, pl.DataType] = {
    "business_id": pl.String,
    "date": pl.String,
}

BUSINESS_PARSED_SCHEMA: dict[str, pl.DataType] = {
    "business_id": pl.String,
    "city": pl.String,
    "state": pl.String,
    "postal_code": pl.String,
    "latitude": pl.Float64,
    "longitude": pl.Float64,
    "is_open": pl.Int8,
    "has_attributes": pl.Boolean,
    "n_attributes_present": pl.Int16,
    "price_range": pl.Int8,
    "has_price_range": pl.Boolean,
    "outdoor_seating": pl.Boolean,
    "good_for_kids": pl.Boolean,
    "takeout": pl.Boolean,
    "delivery": pl.Boolean,
    "reservations": pl.Boolean,
    "accepts_credit_cards": pl.Boolean,
    "by_appointment_only": pl.Boolean,
    "alcohol": pl.String,
    "wifi": pl.String,
    "ambience_casual": pl.Boolean,
    "has_parking_any": pl.Boolean,
    "has_hours": pl.Boolean,
    "n_days_open": pl.Int8,
    "open_weekend": pl.Boolean,
    "open_late": pl.Boolean,
    "weekly_open_hours": pl.Float32,
    "has_categories": pl.Boolean,
    "n_categories": pl.Int16,
    "primary_category": pl.String,
    "categories_raw": pl.String,
    "cat_restaurants": pl.Boolean,
    "cat_food": pl.Boolean,
    "cat_nightlife": pl.Boolean,
    "cat_shopping": pl.Boolean,
    "cat_home_services": pl.Boolean,
    "cat_automotive": pl.Boolean,
    "cat_beauty_spas": pl.Boolean,
    "cat_health_medical": pl.Boolean,
}

_WEEKEND_DAYS = frozenset({"Saturday", "Sunday"})
_CATEGORY_FLAGS: tuple[tuple[str, str], ...] = (
    ("cat_restaurants", "restaurants"),
    ("cat_food", "food"),
    ("cat_nightlife", "nightlife"),
    ("cat_shopping", "shopping"),
    ("cat_home_services", "home services"),
    ("cat_automotive", "automotive"),
    ("cat_beauty_spas", "beauty & spas"),
    ("cat_health_medical", "health & medical"),
)


@dataclass(frozen=True)
class MetroSpec:
    """Normalized metro selection criteria and filesystem slug."""

    city: str
    state: str | None
    slug: str
    role: str  # "primary" or "holdout"


def parse_metro_spec(metro: str, role: str) -> MetroSpec:
    """Parse ``'City'`` or ``'City, ST'`` into a normalized :class:`MetroSpec`."""
    if role not in {"primary", "holdout"}:
        raise ValueError(f"role must be 'primary' or 'holdout', got {role!r}")

    raw_parts = [p.strip() for p in metro.split(",")]
    if len(raw_parts) > 2:
        raise ValueError(f"Expected 'City' or 'City, ST', got {metro!r}.")
    if not raw_parts[0]:
        raise ValueError("Metro name cannot be empty.")
    if len(raw_parts) == 2 and not raw_parts[1]:
        raise ValueError(f"State code cannot be empty in {metro!r}.")

    city = raw_parts[0]
    state = raw_parts[1].upper() if len(raw_parts) > 1 else None
    raw_slug = f"{city}_{state}" if state else city
    slug = re.sub(r"[^a-z0-9]+", "_", raw_slug.lower()).strip("_")
    if not slug:
        raise ValueError(f"Metro name {metro!r} produces an empty slug.")
    return MetroSpec(city=city, state=state, slug=slug, role=role)


def resolve_metro_specs(
    data_dir: Path,
    primary_metro: str | None = None,
    holdout_metro: str | None = None,
) -> tuple[MetroSpec, MetroSpec]:
    """Resolve primary and holdout metro specs, auto-reading ``manifest.json`` when omitted."""
    manifest_metros: dict[str, Any] = {}
    manifest_path = data_dir / "manifest.json"
    if (primary_metro is None or holdout_metro is None) and manifest_path.exists():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_metros = manifest_data.get("metros", {})

    def _spec_for(explicit: str | None, role: str, default_name: str) -> MetroSpec:
        if explicit is not None:
            return parse_metro_spec(explicit, role=role)
        info = manifest_metros.get(role)
        if isinstance(info, dict) and info.get("city"):
            city = str(info["city"])
            state = info.get("state")
            metro_str = f"{city}, {state}" if state else city
            return parse_metro_spec(metro_str, role=role)
        return parse_metro_spec(default_name, role=role)

    return (
        _spec_for(primary_metro, "primary", DEFAULT_PRIMARY_METRO),
        _spec_for(holdout_metro, "holdout", DEFAULT_HOLDOUT_METRO),
    )


def _clean_yelp_scalar(val: Any) -> str | None:
    """Strip Yelp's Python-2 unicode prefixes (e.g., ``u'free'``) and map ``None``."""
    if val is None:
        return None
    text = str(val).strip()
    if not text or text.lower() == "none":
        return None
    if len(text) >= 3 and text[0] in {"u", "U"} and text[1] in {"'", '"'} and text[-1] == text[1]:
        text = text[2:-1].strip()
    elif len(text) >= 2 and text[0] in {"'", '"'} and text[-1] == text[0]:
        text = text[1:-1].strip()
    if not text or text.lower() == "none":
        return None
    return text


def _parse_bool_attr(val: Any) -> bool | None:
    cleaned = _clean_yelp_scalar(val)
    if cleaned is None:
        return None
    lowered = cleaned.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    return None


def _parse_int_attr(val: Any) -> int | None:
    cleaned = _clean_yelp_scalar(val)
    if cleaned is None:
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None


def _parse_nested_dict_attr(val: Any) -> dict[str, Any]:
    if isinstance(val, dict):
        return val
    if not isinstance(val, str):
        return {}
    stripped = val.strip()
    if not stripped or stripped.lower() == "none":
        return {}
    try:
        parsed = ast.literal_eval(stripped)
    except (ValueError, SyntaxError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def parse_business_attributes(raw_attrs: dict[str, Any] | None) -> dict[str, Any]:
    """Extract clean typed features from Yelp's nested stringified ``attributes`` dict."""
    if not isinstance(raw_attrs, dict) or not raw_attrs:
        return {
            "has_attributes": False,
            "n_attributes_present": 0,
            "price_range": None,
            "has_price_range": False,
            "outdoor_seating": None,
            "good_for_kids": None,
            "takeout": None,
            "delivery": None,
            "reservations": None,
            "accepts_credit_cards": None,
            "by_appointment_only": None,
            "alcohol": "unknown",
            "wifi": "unknown",
            "ambience_casual": None,
            "has_parking_any": None,
        }

    n_present = sum(1 for v in raw_attrs.values() if _clean_yelp_scalar(v) is not None)
    price = _parse_int_attr(raw_attrs.get("RestaurantsPriceRange2"))
    if price is not None and not (1 <= price <= 4):
        price = None

    alcohol_raw = _clean_yelp_scalar(raw_attrs.get("Alcohol"))
    alcohol = alcohol_raw.lower() if alcohol_raw is not None else "unknown"
    if alcohol not in {"none", "beer_and_wine", "full_bar"}:
        alcohol = "unknown"

    wifi_raw = _clean_yelp_scalar(raw_attrs.get("WiFi"))
    wifi = wifi_raw.lower() if wifi_raw is not None else "unknown"
    if wifi not in {"no", "free", "paid"}:
        wifi = "unknown"

    ambience = _parse_nested_dict_attr(raw_attrs.get("Ambience"))
    ambience_casual = _parse_bool_attr(ambience.get("casual")) if ambience else None

    parking = _parse_nested_dict_attr(raw_attrs.get("BusinessParking"))
    if parking:
        parking_vals = [_parse_bool_attr(v) for v in parking.values()]
        known_vals = [v for v in parking_vals if v is not None]
        has_parking_any: bool | None = any(known_vals) if known_vals else None
    else:
        has_parking_any = None

    return {
        "has_attributes": n_present > 0,
        "n_attributes_present": n_present,
        "price_range": price,
        "has_price_range": price is not None,
        "outdoor_seating": _parse_bool_attr(raw_attrs.get("OutdoorSeating")),
        "good_for_kids": _parse_bool_attr(raw_attrs.get("GoodForKids")),
        "takeout": _parse_bool_attr(raw_attrs.get("RestaurantsTakeOut")),
        "delivery": _parse_bool_attr(raw_attrs.get("RestaurantsDelivery")),
        "reservations": _parse_bool_attr(raw_attrs.get("RestaurantsReservations")),
        "accepts_credit_cards": _parse_bool_attr(raw_attrs.get("BusinessAcceptsCreditCards")),
        "by_appointment_only": _parse_bool_attr(raw_attrs.get("ByAppointmentOnly")),
        "alcohol": alcohol,
        "wifi": wifi,
        "ambience_casual": ambience_casual,
        "has_parking_any": has_parking_any,
    }


def _parse_hhmm(token: str) -> int | None:
    parts = token.strip().split(":")
    if len(parts) != 2:
        return None
    try:
        hours = int(parts[0])
        minutes = int(parts[1])
    except ValueError:
        return None
    if not (0 <= hours <= 24 and 0 <= minutes < 60) or (hours == 24 and minutes > 0):
        return None
    return hours * 60 + minutes


def parse_business_hours(raw_hours: dict[str, str] | None) -> dict[str, Any]:
    """Parse Yelp's weekday ``hours`` dict including late-night wrap-around shifts."""
    if not isinstance(raw_hours, dict) or not raw_hours:
        return {
            "has_hours": False,
            "n_days_open": 0,
            "open_weekend": False,
            "open_late": False,
            "weekly_open_hours": 0.0,
        }

    n_days_open = 0
    open_weekend = False
    open_late = False
    total_minutes = 0

    for day, span in raw_hours.items():
        if not isinstance(span, str) or "-" not in span:
            continue
        start_str, end_str = span.split("-", 1)
        start_min = _parse_hhmm(start_str)
        end_min = _parse_hhmm(end_str)
        if start_min is None or end_min is None:
            continue

        n_days_open += 1
        if day in _WEEKEND_DAYS:
            open_weekend = True

        if start_min == 0 and end_min == 0:
            # Yelp represents 24-hour schedules as "0:0-0:0".
            duration = 24 * 60
            open_late = True
        elif end_min <= start_min:
            # Wraps past midnight (e.g., "11:0-1:0" or "16:0-0:0").
            duration = (24 * 60 - start_min) + end_min
            open_late = True
        else:
            duration = end_min - start_min
            if end_min >= 22 * 60:
                open_late = True

        total_minutes += duration

    return {
        "has_hours": n_days_open > 0,
        "n_days_open": n_days_open,
        "open_weekend": open_weekend,
        "open_late": open_late,
        "weekly_open_hours": round(total_minutes / 60.0, 2),
    }


def parse_business_categories(raw_categories: str | None) -> dict[str, Any]:
    """Parse comma-separated Yelp business ``categories`` into stable indicators."""
    if not raw_categories or not isinstance(raw_categories, str):
        base: dict[str, Any] = {
            "has_categories": False,
            "n_categories": 0,
            "primary_category": "Unknown",
            "categories_raw": "",
        }
        for col, _ in _CATEGORY_FLAGS:
            base[col] = False
        return base

    cats = [c.strip() for c in raw_categories.split(",") if c.strip()]
    if not cats:
        return parse_business_categories(None)

    lowered = {c.lower() for c in cats}
    out: dict[str, Any] = {
        "has_categories": True,
        "n_categories": len(cats),
        "primary_category": cats[0],
        "categories_raw": ", ".join(cats),
    }
    for col, needle in _CATEGORY_FLAGS:
        out[col] = needle in lowered
    return out


def extract_metro_businesses(business_path: Path, metro: MetroSpec) -> pl.DataFrame:
    """Stream ``business.json`` and return parsed metro businesses with snapshot fields dropped."""
    target_city = metro.city.strip().lower()
    target_state = metro.state.strip().upper() if metro.state else None

    rows: list[dict[str, Any]] = []
    with business_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rec_city = str(rec.get("city") or "").strip().lower()
            if rec_city != target_city:
                continue
            rec_state = str(rec.get("state") or "").strip().upper()
            if target_state is not None and rec_state != target_state:
                continue

            parsed_row: dict[str, Any] = {
                "business_id": str(rec["business_id"]),
                "city": str(rec.get("city") or "").strip(),
                "state": rec_state,
                "postal_code": str(rec.get("postal_code") or "").strip(),
                "latitude": float(rec["latitude"]) if rec.get("latitude") is not None else None,
                "longitude": float(rec["longitude"]) if rec.get("longitude") is not None else None,
                "is_open": int(rec.get("is_open") or 0),
            }
            parsed_row.update(parse_business_attributes(rec.get("attributes")))
            parsed_row.update(parse_business_hours(rec.get("hours")))
            parsed_row.update(parse_business_categories(rec.get("categories")))
            rows.append(parsed_row)

    df = (
        pl.DataFrame(rows, schema=BUSINESS_PARSED_SCHEMA)
        if rows
        else pl.DataFrame(schema=BUSINESS_PARSED_SCHEMA)
    )
    if df.is_empty():
        return df.with_columns(
            pl.lit(0, dtype=pl.Int32).alias("postal_business_density"),
            pl.lit(0, dtype=pl.Int32).alias("postal_same_primary_cat_density"),
        )

    return df.with_columns(
        pl.when(pl.col("postal_code") != "")
        .then(pl.len().over("postal_code"))
        .otherwise(0)
        .cast(pl.Int32)
        .alias("postal_business_density"),
        pl.when(pl.col("postal_code") != "")
        .then(pl.len().over(["postal_code", "primary_category"]))
        .otherwise(0)
        .cast(pl.Int32)
        .alias("postal_same_primary_cat_density"),
    ).sort("business_id")


def _validate_raw_files(raw_dir: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    missing: list[str] = []
    for table_name, filename in RAW_YELP_FILES.items():
        path = raw_dir / filename
        if not path.exists():
            missing.append(str(path))
        paths[table_name] = path
    if missing:
        raise FileNotFoundError(
            "Missing required raw Yelp NDJSON file(s):\n  " + "\n  ".join(missing)
        )
    return paths


def extract_metro_tables(raw_dir: Path, metro: MetroSpec) -> dict[str, pl.DataFrame]:
    """Extract all 5 Yelp tables for a single metro without snapshot leakage columns."""
    paths = _validate_raw_files(raw_dir)
    businesses = extract_metro_businesses(paths["business"], metro)
    if businesses.is_empty():
        raise ValueError(
            f"No businesses matched metro {metro.city!r}"
            + (f" ({metro.state})" if metro.state else "")
            + f" in {paths['business']}"
        )

    biz_ids_lf = businesses.select("business_id").lazy()

    reviews = (
        pl.scan_ndjson(paths["review"], schema=REVIEW_RAW_SCHEMA, low_memory=True)
        .join(biz_ids_lf, on="business_id", how="semi")
        .with_columns(
            pl.col("date").str.to_datetime("%Y-%m-%d %H:%M:%S").alias("review_ts"),
            (pl.col("stars") <= NEGATIVE_STAR_THRESHOLD).cast(pl.Int8).alias("target_neg"),
        )
        .drop("date")
        .sort(["business_id", "review_ts", "review_id"])
        .collect()
    )

    user_ids_lf = reviews.select("user_id").unique().lazy()
    users = (
        pl.scan_ndjson(paths["user"], schema=USER_RAW_SCHEMA, low_memory=True)
        .join(user_ids_lf, on="user_id", how="semi")
        .with_columns(
            pl.col("yelping_since").str.to_datetime("%Y-%m-%d %H:%M:%S").alias("yelping_since_ts"),
        )
        .drop("yelping_since")
        .sort("user_id")
        .collect()
    )

    tips = (
        pl.scan_ndjson(paths["tip"], schema=TIP_RAW_SCHEMA, low_memory=True)
        .join(biz_ids_lf, on="business_id", how="semi")
        .with_columns(
            pl.col("date").str.to_datetime("%Y-%m-%d %H:%M:%S").alias("tip_ts"),
            pl.concat_str(
                [
                    pl.col("business_id"),
                    pl.col("user_id"),
                    pl.col("date"),
                    pl.col("text").fill_null(""),
                ],
                separator="\x1f",
            )
            .hash(seed=42)
            .cast(pl.String)
            .alias("tip_id"),
        )
        .drop("date")
        .sort(["business_id", "tip_ts", "tip_id"])
        .collect()
    )

    checkins = (
        pl.scan_ndjson(paths["checkin"], schema=CHECKIN_RAW_SCHEMA, low_memory=True)
        .join(biz_ids_lf, on="business_id", how="semi")
        .with_columns(pl.col("date").str.split(","))
        .explode("date")
        .with_columns(pl.col("date").str.strip_chars().alias("_date_clean"))
        .filter(pl.col("_date_clean") != "")
        .with_columns(
            pl.col("_date_clean").str.to_datetime("%Y-%m-%d %H:%M:%S").alias("checkin_ts")
        )
        .select(["business_id", "checkin_ts"])
        .sort(["business_id", "checkin_ts"])
        .collect()
    )

    return {
        "businesses": businesses,
        "reviews": reviews,
        "users": users,
        "tips": tips,
        "checkins": checkins,
    }


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summarize_metro(
    metro: MetroSpec,
    tables: dict[str, pl.DataFrame],
    modeling: pl.DataFrame,
    file_hashes: dict[str, str],
) -> dict[str, Any]:
    split_counts = {
        str(row["split"]): int(row["len"])
        for row in modeling.group_by("split").len().sort("split").to_dicts()
    }
    min_ts = modeling["review_ts"].min()
    max_ts = modeling["review_ts"].max()
    return {
        "city": metro.city,
        "state": metro.state,
        "slug": metro.slug,
        "role": metro.role,
        "counts": {
            "businesses": tables["businesses"].height,
            "reviews": tables["reviews"].height,
            "users": tables["users"].height,
            "tips": tables["tips"].height,
            "checkin_events": tables["checkins"].height,
            "modeling_rows": modeling.height,
        },
        "review_date_range": {
            "min": min_ts.isoformat() if min_ts is not None else None,
            "max": max_ts.isoformat() if max_ts is not None else None,
        },
        "split_counts": split_counts,
        "files_sha256": file_hashes,
    }


def build_metro_datasets(
    raw_dir: Path,
    out_dir: Path,
    primary_metro: str = DEFAULT_PRIMARY_METRO,
    holdout_metro: str = DEFAULT_HOLDOUT_METRO,
    *,
    max_prior_reviews: int = DEFAULT_MAX_PRIOR_REVIEWS,
    max_prior_tips: int = DEFAULT_MAX_PRIOR_TIPS,
) -> dict[str, Any]:
    """Extract primary & holdout metros, build PIT tables, and write SHA-256 manifest."""
    primary_spec = parse_metro_spec(primary_metro, role="primary")
    holdout_spec = parse_metro_spec(holdout_metro, role="holdout")
    if primary_spec.slug == holdout_spec.slug:
        raise ValueError(
            f"primary_metro ({primary_metro!r}) and holdout_metro ({holdout_metro!r}) "
            "must be distinct cities."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    metro_summaries: dict[str, Any] = {}

    for spec in (primary_spec, holdout_spec):
        tables = extract_metro_tables(raw_dir, spec)
        modeling = build_point_in_time_features(
            businesses=tables["businesses"],
            reviews=tables["reviews"],
            users=tables["users"],
            tips=tables["tips"],
            checkins=tables["checkins"],
            metro_role=spec.role,
        )
        prior_texts = build_prior_text_windows(
            reviews=tables["reviews"],
            tips=tables["tips"],
            max_prior_reviews=max_prior_reviews,
            max_prior_tips=max_prior_tips,
        )

        metro_dir = out_dir / spec.slug
        metro_dir.mkdir(parents=True, exist_ok=True)

        outputs: dict[str, pl.DataFrame] = {
            "businesses.parquet": tables["businesses"],
            "reviews.parquet": tables["reviews"],
            "users.parquet": tables["users"],
            "tips.parquet": tables["tips"],
            "checkins.parquet": tables["checkins"],
            "modeling_features.parquet": modeling,
            "prior_texts.parquet": prior_texts,
        }
        file_hashes: dict[str, str] = {}
        for filename, frame in outputs.items():
            dest = metro_dir / filename
            frame.write_parquet(dest)
            rel_key = f"{spec.slug}/{filename}"
            file_hashes[rel_key] = sha256_file(dest)

        metro_summaries[spec.role] = _summarize_metro(spec, tables, modeling, file_hashes)

    manifest = {
        "schema_version": "1.0",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "max_prior_reviews": max_prior_reviews,
        "max_prior_tips": max_prior_tips,
        "metros": metro_summaries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
