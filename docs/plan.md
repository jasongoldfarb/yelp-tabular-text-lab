# Architecture & Verification Specification

This document describes the data flow, leakage-prevention contracts, module layout, and automated CI guarantees for `yelp-tabular-text-lab`.

> [!NOTE]
> **Code-only repository:** This repository distributes source code, tiny 100% synthetic test fixtures, and unexecuted notebook templates only. No raw Yelp data, derived aggregate CSVs, generated PDFs, or executed outputs are tracked in git. Users download the Yelp Open Dataset directly from [https://business.yelp.com/data/resources/open-dataset/](https://business.yelp.com/data/resources/open-dataset/) under the Yelp Dataset Terms of Use and generate all outputs locally.

---

## 1. End-to-End Data Flow

```mermaid
flowchart LR
    Raw["5 Raw JSON Tables (local data/raw/)"] --> Build["build.py: Metro filter & nested JSON parse"]
    Build --> PIT["point_in_time.py: Strict prior_ts < t_anchor"]
    PIT --> Frames["modeling_features.parquet + prior_texts.parquet"]
    Frames --> Splits["Warm-up <2015 | Train 2015-17 | Val 2018 | Test A 2019 | Test B 2020-21 | Test C Holdout 2019"]
    Splits --> Ladder["text_features.py + benchmark.py: M0-M3+"]
    Ladder --> Eval["evaluation.py: ROC/PR-AUC, Brier/ECE, Top-k%, 5k Bootstraps, Cold Start"]
    Eval --> Reports["Local results/, notebooks/, 2-page PDF reports"]
```

- **Target:** Binary negative review (`stars <= 2`) anchored at `review_id` (`t_anchor = review_ts`).
- **Framing:** Exploratory driver analysis and controlled text-vs-tabular benchmarking (`review.date` is review-posting time rather than visit time).
- **Local outputs:** `eda`, `benchmark`, `evaluate`, and `carousels` write exclusively to gitignored local directories (`data/local/` and `results/`).

---

## 2. Point-in-Time & Leakage Contracts

1. **Snapshot & current-event exclusion:** Static end-of-dataset snapshot fields (`business.stars`, `business.review_count`, `user.average_stars`, `user.review_count`, `user.friends`, `user.elite`, `tip.compliment_count`) and current-event fields (`review.text`, `useful`, `funny`, `cool`) are excluded at read time and never enter model features.
2. **Strict temporal inequality (`prior_ts < t_anchor`):** Expanding and rolling 90-day (`[t - 90d, t)`) business and user histories aggregate by `(entity_id, review_ts)` before shifting so exact-timestamp ties cannot leak into each other. Tips and exploded check-in timestamps join via backward `polars.join_asof(..., allow_exact_matches=False)`.
3. **Fit-boundary isolation:** Category encodings, TF-IDF vectorizers, `skrub.StringEncoder` SVD projections, `GroupKFold(by=business_id)` out-of-fold linear stackers, and `LightGBM` models are fit strictly on the primary `Train` split (`2015-2017`) and early-stopped on `Val` (`2018`).
4. **Cross-metro schema parity:** Primary and holdout metros are processed independently into identical feature schemas with zero city/state strings, coordinates, zip codes, or raw business/user IDs passed as model features.

---

## 3. Package Module Map

| Module | Responsibility |
|---|---|
| [`src/yelp_lab/constants.py`](../src/yelp_lab/constants.py) | Split boundaries, raw filenames, forbidden aggregate columns, and defaults |
| [`src/yelp_lab/build.py`](../src/yelp_lab/build.py) | Streaming `polars` NDJSON metro extractor, nested attributes/hours/check-ins parser, SHA-256 manifest |
| [`src/yelp_lab/point_in_time.py`](../src/yelp_lab/point_in_time.py) | Strict `prior_ts < t_anchor` expanding/90d rolling engine, compact prior-text ID pointers, and zero-NLP text stats |
| [`src/yelp_lab/eda.py`](../src/yelp_lab/eda.py) | Part 1 local EDA profiler writing aggregate tables to `results/part1/` |
| [`src/yelp_lab/text_features.py`](../src/yelp_lab/text_features.py) | Encode-once sparse pooling for `M2a` (TF-IDF OOF) and `M2b` (`skrub.StringEncoder` SVD), cached `all-MiniLM-L6-v2` pooling for `M3`, and `PUBLIC_TERM_BLOCKLIST` |
| [`src/yelp_lab/benchmark.py`](../src/yelp_lab/benchmark.py) | Trains `M0`–`M3+`, scores `Val`/`Test A`/`Test B`/`Test C`, exports local predictions and timing manifest |
| [`src/yelp_lab/evaluation.py`](../src/yelp_lab/evaluation.py) | `--eval-only` suite for global metrics, ECE, tie-invariant Top-k% precision/lift, 5,000 row-paired + business-clustered bootstraps, and cold-start slices |
| [`src/yelp_lab/carousels.py`](../src/yelp_lab/carousels.py) | Generates 2-page 8×10 portrait PDF summary reports locally from `results/` CSVs |
| [`src/yelp_lab/cli.py`](../src/yelp_lab/cli.py) | `yelp-lab` CLI (`build`, `eda`, `benchmark`, `evaluate`, `carousels`) |

For the rationale behind each modeling tier and trade-off, see [`docs/methods_and_tradeoffs.md`](methods_and_tradeoffs.md).

---

## 4. Automated CI Verification Contracts

GitHub Actions (`.github/workflows/ci.yml`) runs `ruff`, format checks, and the synthetic-fixture test suite on Python `3.10` and `3.12` with no raw Yelp data:

- **`tests/test_build.py`:** Metro spec parsing, nested Yelp attributes/hours edge cases, snapshot exclusion, cross-metro schema parity, SHA-256 determinism, and CLI smoke tests.
- **`tests/test_point_in_time.py`:** Bitwise future-perturbation invariance (`t_future >= t_anchor`), exact-timestamp tie strict inequality, rolling 90-day boundaries, and two-sided cold-start/window truncation.
- **`tests/test_text_features.py`:** Zero business overlap in `GroupKFold`, bitwise fit-boundary isolation for text transformers, and end-to-end synthetic benchmark smoke test.
- **`tests/test_evaluation.py` & `tests/test_eda_and_carousels.py`:** ECE calculation, order-invariant Top-k% tie handling, paired bootstrap detection, and end-to-end Part 1–3 report generation.
- **`tests/test_privacy_and_posts.py`:** Enforces `.gitignore` rules (`data/raw/`, `data/local/`, `*.parquet`, `results/`, `docs/posts/`), zero tracked data/output/draft files, synthetic-only fixture IDs, empty outputs in committed `notebooks/*.ipynb`, and local blocklist/draft checks when optional local directories exist.
- **`tests/test_fixtures_and_scaffold.py`:** Fixture generator parity, `polars` readability, split coverage, leakage-field presence in raw schema, and CLI flags.
