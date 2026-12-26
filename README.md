# `yelp-tabular-text-lab`

A domain-agnostic Data Science & applied ML experimentation lab built on the **Yelp Open Dataset** (5 relational NDJSON tables, nested attributes/hours/check-ins, and English review/tip text).

## Core Question

> At the moment a customer interacts with a business (`t = review.date`), how well can we predict a negative experience (`stars <= 2`) using strictly point-in-time relational history, do NLP/text features from prior customer reviews actually beat a strong `LightGBM` tabular baseline, and how do those methods hold up under temporal drift (`2020-2021`) and in an unseen city?

---

## Validation Architecture

### 1. Strict Point-in-Time Boundary (`prior_date < t_anchor`)
Yelp's static `business.json` and `user.json` tables store **end-of-dataset (~2022) snapshots** (`business.stars`, `business.review_count`, `user.average_stars`, `user.review_count`). Joining them onto historical reviews leaks years of future ratings.

This lab explicitly excludes those snapshot fields and all current-event fields (`review.text`, `useful`, `funny`, `cool`) by design, reconstructing business and user histories strictly from records with `date < t_anchor` using `polars`.

### 2. Three-Axis Holdout Design
- **Warm-up (`< 2015`)**: Seeds historical lag features so early training rows are not artificially cold-start.
- **Train (`Philadelphia 2015-2017`)** and **Validation (`Philadelphia 2018`)**: All feature encoders, text vectorizers, and models are fit strictly on Philadelphia Train.
- **Test A (`Philadelphia 2019`)**: In-metro, normal-regime chronological holdout.
- **Test B (`Philadelphia 2020-2021`)**: In-metro temporal regime shift (COVID-era drift and calibration decay).
- **Test C (`<holdout-metro> 2019`)**: Zero-retrain out-of-geography transfer test (e.g., Tampa, Tucson, Nashville, or New Orleans) with 100% unseen businesses and different regional vocabulary.

### 3. The 4-Tier Text-in-Tabular Ladder (All `$0` Local, Open-Source)
| Tier | Model | What It Tests |
|---|---|---|
| **M0** | Point-in-time tabular + L2 `LogisticRegression` | Interpretable linear floor |
| **M1** | Point-in-time tabular + `LightGBM` | Strong non-linear tabular baseline |
| **M1+** | `M1` + zero-NLP text metadata & missingness stats | Whether text availability/length captures most of the lift without NLP |
| **M2a** | `M1` + TF-IDF (1-2 grams) + Out-of-Fold Linear Stack | Sparse high-signal complaint words without compression loss |
| **M2b** | `M1` + TF-IDF + `TruncatedSVD` (20-30 components) | Dense compression baseline via `skrub` |
| **M3** | `M1` + mean-pooled `all-MiniLM-L6-v2` embeddings | Semantic generalization in-city (`Test A`) and cross-city (`Test C`) |

---

## 3-Part Series Roadmap

1. **Part 1 — EDA & Relational Merge Walkthrough**: Profiling all 5 raw Yelp JSON tables, joining and aggregating to 1 row per review without fan-out or snapshot leakage, and inspecting base-rate shifts, cold-start rates, and text coverage in Philadelphia.
2. **Part 2 — 4 Ways to Put Text into `LightGBM`**: Comparing `Text Stats`, `TF-IDF + OOF Stack`, `TF-IDF + SVD`, and `all-MiniLM-L6-v2` embeddings against tabular `LightGBM` using 5,000 paired bootstraps, calibration (Brier/ECE), and runtime/complexity tradeoffs.
3. **Part 3 — Same Model, Next Year, Different City**: Zero-retrain stress testing on `2020-2021` temporal drift and an unseen `--holdout-metro` city, two-sided cold-start slices, and top-10% operational triage lift.

---

## Yelp Dataset License & Local Setup

Per Yelp's Dataset License, **this repository never commits raw Yelp JSON files or row-level derived parquet files**. Instead, it ships a deterministic local build pipeline, frozen aggregate-only results, and tiny synthetic fixtures so CI verifies every join, leakage guard, and modeling pipeline without raw data.

### Quickstart (Development & Synthetic CI)

```bash
# Install with uv (Python 3.10+)
uv sync --extra dev

# Run linter and synthetic test suite (no raw Yelp data required)
uv run ruff check .
uv run pytest
```

To also install optional dense embedding (`sentence-transformers`) and notebook dependencies:

```bash
uv sync --extra dev --extra embeddings --extra notebooks
```

### Running on the Real Yelp Open Dataset

1. Accept the Yelp Dataset License and download the JSON archive from [https://www.yelp.com/dataset](https://www.yelp.com/dataset).
2. Extract the 5 JSON files into `data/raw/` (gitignored):
   - `data/raw/yelp_academic_dataset_business.json`
   - `data/raw/yelp_academic_dataset_review.json`
   - `data/raw/yelp_academic_dataset_user.json`
   - `data/raw/yelp_academic_dataset_tip.json`
   - `data/raw/yelp_academic_dataset_checkin.json`
3. Build local metro modeling tables (try any Yelp metro for `--holdout-metro`, such as `Tampa`, `Tucson`, `Nashville`, or `New Orleans`):

```bash
uv run yelp-lab build \
  --raw-dir data/raw \
  --out-dir data/local \
  --metro Philadelphia \
  --holdout-metro Tampa
```

---

## Repository Structure

```text
yelp-tabular-text-lab/
├── .github/workflows/ci.yml   # Lint + synthetic test suite on Python 3.10 & 3.12
├── docs/
│   ├── plan.md                # Full project blueprint
│   └── posts/                 # LinkedIn 3-part shareout drafts
├── notebooks/                 # Executed read-only walkthrough notebooks (Parts 1-3)
├── results/                   # Frozen aggregate-only CSVs & 2-slide carousel PDFs
├── src/yelp_lab/              # Core package (polars ETL, PIT features, text ladder, eval)
├── tests/
│   ├── fixtures/raw_yelp/     # Tiny 100% synthetic 5-table Yelp NDJSON fixtures
│   └── ...                    # Unit, leakage-invariance, schema, and privacy tests
├── data/raw/                  # [gitignored] Raw Yelp JSON archive (user-provided)
└── data/local/                # [gitignored] Local metro parquet tables & cached embeddings
```

---

## Prior Art and Tools

This lab builds on open-source tooling and established prior art:

- **`polars` & `pyarrow`**: Streaming NDJSON parsing and point-in-time (`over`, `join_asof`, rolling window) feature engineering.
- **`skrub`**: Tabular/text encoding (`TableVectorizer`, `StringEncoder`, `TextEncoder`) inside `scikit-learn` pipelines.
- **`LightGBM` & `scikit-learn`**: Tabular GBDT and linear baselines, calibration, and core evaluation metrics.
- **`sentence-transformers` (`all-MiniLM-L6-v2`)**: Local `$0` dense semantic embeddings.
- **`scipy`**: Bootstrap reference utilities alongside custom paired and business-clustered resampling.
- **`featuretools` & `Feast` docs**: Reference points for cutoff-time / point-in-time feature correctness.
- **AutoGluon multimodal tabular+text benchmarks**: Prior art contextualizing the tabular-only vs. TF-IDF vs. embedding comparison (TF-IDF plus out-of-fold linear stacking is also a common pattern in tabular+text competitions).
- **`Yelp/dataset-examples`**: Historical schema reference for Yelp's nested JSON quirks (replaced here with a modern streaming `polars` parser).
