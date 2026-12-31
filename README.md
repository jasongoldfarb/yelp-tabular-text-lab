# `yelp-tabular-text-lab`

A domain-agnostic, **code-only** Data Science & applied ML experimentation lab designed to run locally on the **Yelp Open Dataset** (5 relational NDJSON tables, nested attributes/hours/check-ins, and English review/tip text).

## Core Question

> What drives a negative Yelp review (`stars <= 2`), how much lift do NLP/text features from strictly prior customer reviews (`ts < review.date`) add over a strong `LightGBM` tabular baseline, and which signals hold up under a temporal behavioral shift (`2020-2021`) and zero-retrain transfer to an unseen city?

---

## Validation Architecture

### 1. Strict Point-in-Time Boundary (`prior_date < t_anchor`)
Yelp's static `business.json` and `user.json` tables store **end-of-dataset snapshots** (`business.stars`, `business.review_count`, `user.average_stars`, `user.review_count`). Joining them onto historical reviews leaks future ratings.

This lab explicitly excludes those snapshot fields and all current-event fields (`review.text`, `useful`, `funny`, `cool`) by design, reconstructing business and user histories strictly from records with `date < t_anchor` using `polars`.

### 2. Three-Axis Holdout Design
- **Warm-up (`< 2015`)**: Seeds historical lag features so early training rows are not artificially cold-start.
- **Train (`Philadelphia 2015-2017`)** and **Validation (`Philadelphia 2018`)**: All feature encoders, text vectorizers, and models are fit strictly on the primary Train split.
- **Test A (`Philadelphia 2019`)**: In-metro, normal-regime chronological holdout.
- **Test B (`Philadelphia 2020-2021`)**: In-metro temporal regime shift (drift and calibration decay).
- **Test C (`<holdout-metro> 2019`)**: Zero-retrain out-of-geography transfer test (configurable for `Tampa`, `Tucson`, `Nashville`, `New Orleans`, and more) with 100% unseen businesses and different regional vocabulary.

### 3. The Text-in-Tabular Ladder (All `$0` Local, Open-Source)
| Tier | Model | What It Tests |
|---|---|---|
| **M0** | Point-in-time tabular + L2 `LogisticRegression` | Interpretable linear floor |
| **M1** | Point-in-time tabular + `LightGBM` | Strong non-linear tabular baseline (no text) |
| **M1+** | `M1` + zero-NLP text metadata & missingness stats | Whether text availability/length captures lift without NLP |
| **M2a** | `M1` + TF-IDF (1-2 grams) + 5-fold `GroupKFold(by=business_id)` OOF Linear Stack | Sparse complaint terms without business-level memorization |
| **M2b** | `M1` + `skrub.StringEncoder` (TF-IDF + 30d `TruncatedSVD`) | Dense compression baseline via `skrub` |
| **M3** | `M1` + mean-pooled `all-MiniLM-L6-v2` embeddings + 5-fold `GroupKFold(by=business_id)` OOF Stack | Semantic generalization in-city (`Test A`), under drift (`Test B`), and cross-city (`Test C`) |
| **M3+** | `M1` + Text Stats + TF-IDF OOF + MiniLM OOF | Combined upper-bound check against `M3` alone |

For the rationale behind every feature family, text transformation, and evaluation guardrail, see [`docs/methods_and_tradeoffs.md`](docs/methods_and_tradeoffs.md).

---

## 3-Part Walkthrough Notebooks (Run Locally)

All notebooks are shipped **unexecuted** (zero embedded dataset outputs). Run the local CLI pipeline below first to generate `results/part1/`, `results/part2/`, and `results/part3/` on your own Yelp download, then execute each notebook locally:

| Part | Focus | Notebook Template |
|---|---|---|
| **Part 1** | **EDA & Relational Merge Walkthrough** — Profiling all 5 raw Yelp JSON tables, rebuilding strict point-in-time history in `polars`, and inspecting base-rate shifts, cold-start rates, and price-tier missingness. | [`part1_yelp_eda_and_joins.ipynb`](notebooks/part1_yelp_eda_and_joins.ipynb) |
| **Part 2** | **4 Ways to Put Text into `LightGBM`** — Controlled text ladder from zero-NLP stats to local `MiniLM` embeddings, 5,000 paired & business-clustered bootstraps, calibration, and learned term inspection. | [`part2_text_in_tabular_lab.ipynb`](notebooks/part2_text_in_tabular_lab.ipynb) |
| **Part 3** | **Same Model, Next Year, Different City** — Zero-retrain stress testing on a later temporal window and an unseen `--holdout-metro`, calibration drift, top-10% operational triage, and two-sided cold start. | [`part3_generalization_stress_test.ipynb`](notebooks/part3_generalization_stress_test.ipynb) |

---

## Code-Only Repository & Local Setup

Per the **Yelp Dataset Terms of Use**, **this repository contains code, documentation, and tiny 100% synthetic CI fixtures only**. It never commits or distributes raw Yelp JSON files, row-level parquet files, cached embeddings, derived dataset summaries/CSVs, executed real-data notebook outputs, or generated carousel PDFs.

### Quickstart (Development & Synthetic CI)

```bash
# Install with uv (Python 3.10+)
uv sync --extra dev

# Run linter, format check, and synthetic unit/guardrail tests (no raw Yelp data required)
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

To also install optional dense embedding (`sentence-transformers`) and notebook dependencies:

```bash
uv sync --extra dev --extra embeddings --extra notebooks
```

### Running Locally on Your Own Yelp Open Dataset Download

1. Review and accept the Yelp Dataset Terms of Use and download the JSON archive directly from [https://business.yelp.com/data/resources/open-dataset/](https://business.yelp.com/data/resources/open-dataset/).
2. Extract the 5 JSON files into `data/raw/` (gitignored):
   - `data/raw/yelp_academic_dataset_business.json`
   - `data/raw/yelp_academic_dataset_review.json`
   - `data/raw/yelp_academic_dataset_user.json`
   - `data/raw/yelp_academic_dataset_tip.json`
   - `data/raw/yelp_academic_dataset_checkin.json`
3. Run the full local pipeline via `yelp-lab`:

```bash
# 1. Extract primary and holdout metro slices & build strict point-in-time tables
uv run yelp-lab build \
  --raw-dir data/raw \
  --out-dir data/local \
  --metro "Philadelphia, PA" \
  --holdout-metro "Tampa, FL"

# 2. Export Part 1 local EDA CSVs (to gitignored results/part1/)
#    (--metro / --holdout-metro may also be omitted to auto-resolve from data/local/manifest.json)
uv run yelp-lab eda \
  --metro "Philadelphia, PA" \
  --holdout-metro "Tampa, FL"

# 3. Train M0-M3+ on primary Train and score Val / Test A / Test B / Test C
#    (omit --with-embeddings to skip local MiniLM encoding)
uv run yelp-lab benchmark \
  --metro "Philadelphia, PA" \
  --holdout-metro "Tampa, FL" \
  --with-embeddings

# 4. Run Part 2 & Part 3 evaluation (5,000 paired + business-clustered bootstraps)
uv run yelp-lab evaluate --part 2 --eval-only
uv run yelp-lab evaluate --part 3 --eval-only

# 5. Generate 2-page 8x10 portrait PDF summary reports locally from results/
uv run yelp-lab carousels --part 1
uv run yelp-lab carousels --part 2
uv run yelp-lab carousels --part 3
```

### Try Any Holdout Metro

Pass any city (or `"City, ST"`) present in `business.json`—such as `"Nashville, TN"`, `"New Orleans, LA"`, or `"Tucson, AZ"`—to test zero-retrain transfer locally:

```bash
uv run yelp-lab build \
  --raw-dir data/raw \
  --out-dir data/local \
  --metro "Philadelphia, PA" \
  --holdout-metro "Nashville, TN"

uv run yelp-lab eda --metro "Philadelphia, PA" --holdout-metro "Nashville, TN"
uv run yelp-lab benchmark --metro "Philadelphia, PA" --holdout-metro "Nashville, TN" --with-embeddings
```

---

## Repository Structure

```text
yelp-tabular-text-lab/
├── .github/workflows/ci.yml   # Lint, format & synthetic test suite on Python 3.10 & 3.12
├── docs/
│   ├── methods_and_tradeoffs.md # Feature families, text ladder pros/cons & guardrails
│   └── plan.md                  # Architecture & verification specification
├── notebooks/                 # Unexecuted walkthrough templates (Parts 1-3)
├── src/yelp_lab/              # Core package (polars ETL, PIT engine, text ladder, eval, CLI)
├── tests/
│   ├── fixtures/raw_yelp/     # Tiny 100% synthetic 5-table Yelp NDJSON fixtures
│   └── ...                    # Unit, PIT-invariance, fit-boundary, privacy & cleared-output tests
├── data/raw/                  # [gitignored] Raw Yelp JSON archive (user-provided)
├── data/local/                # [gitignored] Local metro parquet tables, predictions & embeddings
└── results/                   # [gitignored] Generated locally from user-provided Yelp data
```

---

## Tools Used & Prior Art

### Core Tools Used in This Repository
- **`polars` & `pyarrow`**: Streaming NDJSON parsing, nested JSON extraction, and strict point-in-time (`over`, `join_asof`, rolling window) feature engineering.
- **`LightGBM` & `scikit-learn`**: Tabular GBDT and linear baselines, `GroupKFold` OOF stacking, TF-IDF vectorization, calibration curves, and core evaluation metrics.
- **`skrub` (`StringEncoder`)**: TF-IDF (1-2 grams) + 30-dim `TruncatedSVD` compression baseline (`M2b`).
- **`sentence-transformers` (`all-MiniLM-L6-v2`)**: Local `$0` dense semantic embeddings (`M3`, cached locally on Apple Silicon MPS / CPU).
- **`matplotlib`**: Static charts inside local notebooks and 2-page portrait PDF summary reports.

### Conceptual Prior Art
- **`featuretools` & `Feast` docs**: Reference points for cutoff-time and point-in-time feature correctness (implemented directly in `polars` here).
- **AutoGluon multimodal tabular+text benchmarks**: Prior art contextualizing the tabular-only vs. TF-IDF vs. embedding comparison (TF-IDF plus out-of-fold linear stacking is also a common pattern in tabular+text competitions).
- **`Yelp/dataset-examples`**: Historical schema reference for Yelp's nested JSON quirks (replaced here with a modern streaming `polars` parser).

---

## License

The source code in this repository is licensed under the MIT License — see [LICENSE](LICENSE) for details.

**No Yelp data, derived dataset summaries, metrics, or charts are distributed in this repository.** Users must independently obtain the [Yelp Open Dataset](https://business.yelp.com/data/resources/open-dataset/) and comply with the Yelp Dataset Terms of Use to run the pipeline locally; any public sharing or publication of outputs generated locally from the dataset is governed by those terms. Optional pretrained model weights (`sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0) are downloaded locally at runtime when `--with-embeddings` is enabled and remain subject to their original provider license.

This is an independent, non-commercial educational project and is not affiliated with, endorsed by, or sponsored by Yelp Inc.
