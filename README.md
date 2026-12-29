# `yelp-tabular-text-lab`

A domain-agnostic Data Science & applied ML experimentation lab built on the **Yelp Open Dataset** (5 relational NDJSON tables, nested attributes/hours/check-ins, and English review/tip text).

## Core Question

> What drives a negative Yelp review (`stars <= 2`), how much lift do NLP/text features from strictly prior customer reviews (`ts < review.date`) add over a strong `LightGBM` tabular baseline, and which signals hold up under a real behavioral shift (`2020-2021` COVID) and zero-retrain transfer to an unseen city (`Tampa 2019`)?

---

## Headline Results & Model Choice

All models were trained strictly on **Philadelphia `2015-2017`**, early-stopped on **Philadelphia `2018`**, and evaluated with **zero retraining** across three chronological and geographic holdouts (aggregate CSVs in [`results/`](results/)).

| Holdout Regime | Model | ROC-AUC | PR-AUC | ECE (10-bin) | Top-10% Precision (Lift) |
|---|---|---:|---:|---:|---:|
| **Test A: Philadelphia 2019**<br>(`n=101,183`, `21.6%` neg) | `M0` LogReg (Tabular) | 0.8014 | 0.5643 | 0.0174 | 67.6% (3.13x) |
| | **`M1` LightGBM (No Text, `8s`)** | **0.8183** | **0.5902** | 0.0068 | 69.9% (3.24x) |
| | `M2a` + TF-IDF OOF (`11m`) | 0.8189 | 0.5923 | 0.0077 | 69.9% (3.24x) |
| | `M3` + MiniLM OOF (`87m` one-time MPS encode) | 0.8189 | 0.5926 | **0.0064** | **70.3% (3.26x)** |
| | `M3+` Combined (Stats+TF-IDF+MiniLM) | **0.8193** | **0.5935** | 0.0069 | 70.1% (3.25x) |
| **Test B: Philadelphia 2020-2021 COVID**<br>(`n=103,125`, `23.2%` neg, zero retrain) | `M1` LightGBM (No Text) | 0.8313 | 0.6385 | 0.0132 | 75.6% (3.25x) |
| | `M2a` + TF-IDF OOF | 0.8318 | 0.6398 | 0.0131 | 75.8% (3.26x) |
| | **`M3` + MiniLM OOF** | **0.8326** | **0.6416** | **0.0111** | **76.2% (3.28x)** |
| **Test C: Tampa 2019**<br>(`n=63,880`, `24.8%` neg, 100% unseen businesses) | `M1` LightGBM (No Text) | 0.8185 | 0.6292 | 0.0092 | 76.0% (3.07x) |
| | `M2a` + TF-IDF OOF | 0.8188 | 0.6308 | 0.0067 | 76.0% (3.07x) |
| | **`M3` + MiniLM OOF** | **0.8190** | **0.6309** | **0.0050** | **76.0% (3.07x)** |

### Which model would I choose?

- **For exploratory driver analysis (default): no-text `LightGBM` (`M1`).** Trains in `8` seconds, reaches ~99% of the best model's top-10% triage precision across all three holdouts, and surfaces clear drivers (a business's prior average stars and negative rate, its category, and the reviewer's own prior history).
- **For scoring across time shifts and new cities: `M1` + `MiniLM` OOF (`M3`).** The only text representation that stayed statistically significant under 5,000 business-clustered bootstrap draws across all three holdouts, with the tightest probability calibration (ECE) in every regime.
- **Skip TF-IDF for cross-city transfer:** Context-specific Philadelphia terms (`ppa`, `amish`, `rocky`) helped inside Philly (`M2a` tied `M3` on `Test A` for ~8x less compute), but did not generalize to Tampa, where `M2a` lost business-clustered significance against `M1`.
- **What I would test next:** Cheap post-hoc recalibration on `M1` (since ranking held up under COVID while ECE nearly doubled from `0.0068` to `0.0132`) before paying for more data or embeddings.

### Additional Unseen-City Check (`Tucson, AZ 2019`)

To confirm Tampa was not a one-off, the exact same Philadelphia-trained models were also scored with zero retraining on **Tucson, AZ (`2019`, `n=52,251`, `27.2%` neg, 100% unseen businesses)** — aggregate CSVs in [`results/extra_tucson/`](results/extra_tucson/) *(not included in the LinkedIn series; note that `test_c` rows in `results/extra_tucson/*.csv` retain the default `split_label` string from `evaluation.py`)*.

| Model (`Tucson 2019`, `n=52,251`, `27.2%` neg) | ROC-AUC | PR-AUC | ECE (10-bin) | Top-10% Precision (Lift) | Clustered Bootstrap vs. `M1` (PR-AUC) |
|---|---:|---:|---:|---:|---|
| `M0` LogReg (Tabular) | 0.7908 | 0.5983 | 0.0283 | 72.3% (2.65x) | — |
| **`M1` LightGBM (No Text)** | **0.8102** | **0.6295** | 0.0089 | 75.7% (2.78x) | Reference |
| `M1+` + Text Stats | 0.8097 | 0.6294 | 0.0096 | 75.7% (2.78x) | Lagged `M1` |
| `M2b` + TF-IDF SVD (`skrub`) | 0.8098 | 0.6292 | 0.0108 | 75.4% (2.77x) | Lagged `M1` |
| `M2a` + TF-IDF OOF | 0.8113 | 0.6324 | 0.0081 | 76.1% (2.79x) | `+0.0029` (`p=0.0056`) |
| **`M3` + MiniLM OOF** | 0.8109 | 0.6316 | **0.0077** | 76.0% (2.79x) | **`+0.0021` (`p=0.036`)** |
| `M3+` Combined | **0.8119** | **0.6336** | 0.0080 | **76.1% (2.79x)** | `+0.0042` (`p=0.0004`) |

- **What replicated:** No-text `M1` again delivered ~99% of the best top-10% precision (`75.7%` vs. `76.1%`, non-significant text delta), quick add-ons (`M1+`, `M2b`) still lagged `M1`, and `M3` MiniLM remained statistically significant on PR-AUC (`p=0.036`) and Brier (`p=0.043`) with the **lowest ECE (`0.0077`)** across all four holdouts.
- **Where Tucson differed from Tampa:** Unlike Tampa (where `M2a` TF-IDF lost clustered significance, `p=0.092`), `M2a` stayed significant in Tucson (`p=0.0056`) and statistically tied `M3` head-to-head (`p=0.41`), showing that TF-IDF cross-city transfer varies by city while `M3` remained the most consistent representation across all four holdouts.

---

## Validation Architecture

### 1. Strict Point-in-Time Boundary (`prior_date < t_anchor`)
Yelp's static `business.json` and `user.json` tables store **end-of-dataset (~2022) snapshots** (`business.stars`, `business.review_count`, `user.average_stars`, `user.review_count`). Joining them onto historical reviews leaks years of future ratings (a median of `119` future reviews on a 2015 Philadelphia review).

This lab explicitly excludes those snapshot fields and all current-event fields (`review.text`, `useful`, `funny`, `cool`) by design, reconstructing business and user histories strictly from records with `date < t_anchor` using `polars`.

### 2. Three-Axis Holdout Design
- **Warm-up (`< 2015`)**: Seeds historical lag features so early training rows are not artificially cold-start.
- **Train (`Philadelphia 2015-2017`)** and **Validation (`Philadelphia 2018`)**: All feature encoders, text vectorizers, and models are fit strictly on Philadelphia Train.
- **Test A (`Philadelphia 2019`)**: In-metro, normal-regime chronological holdout.
- **Test B (`Philadelphia 2020-2021`)**: In-metro temporal regime shift (COVID-era drift and calibration decay).
- **Test C (`<holdout-metro> 2019`)**: Zero-retrain out-of-geography transfer test (executed with `Tampa`; configurable for `Tucson`, `Nashville`, `New Orleans`, and more) with 100% unseen businesses and different regional vocabulary.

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

For a deeper breakdown of why each feature family, text transformation, and evaluation guardrail was chosen—including pros, cons, and other approaches—see [`docs/methods_and_tradeoffs.md`](docs/methods_and_tradeoffs.md).

---

## 3-Part Series & Shipped Deliverables

| Part | Focus | Notebook | Carousel (2-Slide PDF) | Frozen CSVs |
|---|---|---|---|---|
| **Part 1** | **EDA & Relational Merge Walkthrough** — Profiling all 5 raw Yelp JSON tables, rebuilding strict point-in-time history in `polars`, and surfacing base-rate shifts, cold-start rates, and informative missingness. | [`part1_yelp_eda_and_joins.ipynb`](notebooks/part1_yelp_eda_and_joins.ipynb) | [`part1_eda_carousel.pdf`](results/carousels/part1_eda_carousel.pdf) | [`results/part1/`](results/part1/) |
| **Part 2** | **4 Ways to Put Text into `LightGBM`** — Controlled text ladder from zero-NLP stats to local `MiniLM` embeddings, 5,000 paired & business-clustered bootstraps, calibration, and learned term inspection. | [`part2_text_in_tabular_lab.ipynb`](notebooks/part2_text_in_tabular_lab.ipynb) | [`part2_text_ladder_carousel.pdf`](results/carousels/part2_text_ladder_carousel.pdf) | [`results/part2/`](results/part2/) |
| **Part 3** | **Same Model, Next Year, Different City** — Zero-retrain stress testing on COVID `2020-2021` and `Tampa 2019`, calibration drift, top-10% operational triage, two-sided cold start, and final model choice. | [`part3_generalization_stress_test.ipynb`](notebooks/part3_generalization_stress_test.ipynb) | [`part3_generalization_carousel.pdf`](results/carousels/part3_generalization_carousel.pdf) | [`results/part3/`](results/part3/) |

---

## Yelp Dataset License & Local Setup

Per Yelp's Dataset License, **this repository never commits raw Yelp JSON files or row-level derived parquet files**. Instead, it ships a deterministic local build pipeline, frozen aggregate-only results, and tiny synthetic fixtures so CI verifies every join, leakage guard, and modeling pipeline without raw data.

### Quickstart (Development & Synthetic CI)

```bash
# Install with uv (Python 3.10+)
uv sync --extra dev

# Run linter, format check, and 36 synthetic unit/guardrail tests (no raw Yelp data required)
uv run ruff check .
uv run ruff format --check .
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
3. Run the full reproducible pipeline via `yelp-lab`:

```bash
# 1. Extract primary and holdout metro slices & build strict point-in-time tables
uv run yelp-lab build \
  --raw-dir data/raw \
  --out-dir data/local \
  --metro Philadelphia \
  --holdout-metro Tampa

# 2. Export Part 1 aggregate-only EDA CSVs
uv run yelp-lab eda

# 3. Train M0-M3+ on Philadelphia Train and score Val / Test A / Test B / Test C
#    (omit --with-embeddings to skip local MiniLM encoding)
uv run yelp-lab benchmark --with-embeddings

# 4. Run Part 2 & Part 3 evaluation (5,000 paired + business-clustered bootstraps)
uv run yelp-lab evaluate --part 2 --eval-only
uv run yelp-lab evaluate --part 3 --eval-only

# 5. Regenerate the 2-slide 8x10 portrait PDF carousels from frozen CSVs
uv run yelp-lab carousels --part 1
uv run yelp-lab carousels --part 2
uv run yelp-lab carousels --part 3
```

### Try Your Own City

Want to test zero-retrain transfer on a different Yelp metro? Re-run step 1 with any city in `business.json`—such as `Nashville`, `New Orleans`, or `Tucson`:

```bash
uv run yelp-lab build \
  --raw-dir data/raw \
  --out-dir data/local \
  --metro Philadelphia \
  --holdout-metro Nashville
```

---

## Repository Structure

```text
yelp-tabular-text-lab/
├── .github/workflows/ci.yml   # Lint, format & 36 synthetic tests on Python 3.10 & 3.12
├── docs/
│   ├── methods_and_tradeoffs.md # Feature families, text ladder pros/cons & guardrails
│   └── plan.md                  # Historic project blueprint & as-built decisions
├── notebooks/                 # Executed read-only walkthrough notebooks (Parts 1-3)
├── results/
│   ├── part1/                 # Frozen EDA & leakage-divergence CSVs (7 files)
│   ├── part2/                 # Frozen text-ladder, bootstrap & signal CSVs (6 files)
│   ├── part3/                 # Frozen drift, triage & cold-start CSVs (5 files)
│   ├── extra_tucson/          # Bonus zero-retrain transfer check on Tucson 2019 (5 files)
│   └── carousels/             # 2-slide 8x10 PDF carousels (Parts 1-3)
├── src/yelp_lab/              # Core package (polars ETL, PIT engine, text ladder, eval, CLI)
├── tests/
│   ├── fixtures/raw_yelp/     # Tiny 100% synthetic 5-table Yelp NDJSON fixtures
│   └── ...                    # Unit, PIT-invariance, fit-boundary, privacy & blocklist tests
├── data/raw/                  # [gitignored] Raw Yelp JSON archive (user-provided)
└── data/local/                # [gitignored] Local metro parquet tables, predictions & cached embeddings
```

---

## Tools Used & Prior Art

### Core Tools Used in This Repository
- **`polars` & `pyarrow`**: Streaming NDJSON parsing, nested JSON extraction, and strict point-in-time (`over`, `join_asof`, rolling window) feature engineering.
- **`LightGBM` & `scikit-learn`**: Tabular GBDT and linear baselines, `GroupKFold` OOF stacking, TF-IDF vectorization, calibration curves, and core evaluation metrics.
- **`skrub` (`StringEncoder`)**: TF-IDF (1-2 grams) + 30-dim `TruncatedSVD` compression baseline (`M2b`).
- **`sentence-transformers` (`all-MiniLM-L6-v2`)**: Local `$0` dense semantic embeddings (`M3`, cached locally on Apple Silicon MPS / CPU).
- **`matplotlib`**: Static publication charts inside notebooks and 2-slide portrait PDF carousels.

### Conceptual Prior Art
- **`featuretools` & `Feast` docs**: Reference points for cutoff-time and point-in-time feature correctness (implemented directly in `polars` here).
- **AutoGluon multimodal tabular+text benchmarks**: Prior art contextualizing the tabular-only vs. TF-IDF vs. embedding comparison (TF-IDF plus out-of-fold linear stacking is also a common pattern in tabular+text competitions).
- **`Yelp/dataset-examples`**: Historical schema reference for Yelp's nested JSON quirks (replaced here with a modern streaming `polars` parser).

---

## License

The source code in this repository is licensed under the MIT License — see [LICENSE](LICENSE) for details.

External datasets (the [Yelp Open Dataset](https://www.yelp.com/dataset)) and third-party pretrained model weights (`all-MiniLM-L6-v2`, Apache-2.0) are not redistributed here and remain subject to their original provider terms and licenses.
