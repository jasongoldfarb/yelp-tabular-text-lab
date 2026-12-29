# Project Plan: `yelp-tabular-text-lab`

> [!NOTE]
> **Status: Completed (`v0.1.0`, Code-Only Public Repo) — As-Built Decisions Along the Way**
> The full pipeline (`src/yelp_lab/`, synthetic CI suite, unexecuted notebook templates, and CLI) is complete and documented in [`README.md`](../README.md). This document is preserved as the original design blueprint with five intentional refinements made during execution:
> 1. **Code-only public repository:** Per the Yelp Dataset Terms of Use, no raw Yelp data, derived aggregate CSVs (`results/`), generated PDFs, or executed real-data notebook outputs are tracked in git. Users download the dataset directly from Yelp and generate all outputs locally.
> 2. **Exploratory driver-analysis framing:** Refined from point-of-visit prediction to exploratory driver modeling because Yelp's `review.date` is review-posting time rather than visit time (strict `prior_date < t_anchor` leakage hygiene remained enforced throughout).
> 3. **Pure `polars` ETL:** Implemented streaming NDJSON scans, nested JSON parsing, and backward `join_asof` directly in `polars` without adding `featuretools` as a dependency.
> 4. **Modeling & privacy enhancements:** Added the `M3+` combined tier (`Stats + TF-IDF OOF + MiniLM OOF`), 5-fold `GroupKFold(by=business_id)` OOF stacking, encode-once CSR sparse pooling, explicit deduplication by document ID before vectorization, and `PUBLIC_TERM_BLOCKLIST` (enforced by CI) to keep derogatory slang and named businesses out of locally generated visuals.
> 5. **Self-contained evaluation:** Implemented calibration drift, tie-invariant Top-k% capacity triage, and 5,000 row-paired + business-clustered bootstraps directly without optional `evidently` or `shap` dependencies.

## Goal Description

Build a standalone Data Science & ML Engineering repository at `/Users/jasongoldfarb/dev/yelp-tabular-text-lab` (completely separate from `automl-scorecard-audit`) and an accompanying **3-part LinkedIn shareout series** focused on **domain-agnostic Data Science & applied ML experimentation**.

Using the **Yelp Open Dataset** (5 normalized relational tables + nested JSON + 100% English review/tip text), the lab explores a practical production ML question:

> **What drives a negative Yelp review (`stars <= 2`) using strictly point-in-time relational history (`prior_date < review.date`)—do NLP/text features from prior customer reviews actually beat a strong `LightGBM` tabular baseline—and how do those methods hold up under temporal drift (`2020–21` COVID) and in an unseen city?**

> [!NOTE]
> **Yelp Licensing & Reproducibility Design:** Yelp's Dataset License prohibits redistributing raw or row-level derived Yelp data on GitHub. This repo will **never** commit raw Yelp rows or row-level parquet files. Instead, it ships:
> 1. A deterministic local build CLI (`yelp-lab build --raw-dir ... --metro Philadelphia --holdout-metro <city>`) that extracts both metro slices into frozen local modeling tables (verified by SHA-256).
> 2. Frozen **aggregate-only CSVs** (metrics, paired bootstraps, calibration, error slices, cross-city generalization) + executed read-only notebooks + `--eval-only` scripts.
> 3. Tiny **synthetic test fixtures** in `tests/` so GitHub Actions CI verifies every join, leakage guard, and text pipeline without raw data.

---

## Locked Decisions

- **Primary Metro:** **Philadelphia** (`PA`) — dense single-city Yelp metro with strong category diversity (~150k–250k reviews).
- **Cross-Geography Generalization Metro (`Test C`):** Configurable via `--holdout-metro` *(e.g., Tampa, Tucson, Nashville, or New Orleans)* — zero-retrain transfer test to an unseen city with different regional vocabulary and 100% unseen businesses, plus an open "try your own city" challenge for readers in the README and Part 3.
- **Target:** Binary negative experience (`stars <= 2`, ~20–25% base rate).
- **Tabular Engine:** `LightGBM` + `LogisticRegression` *(no AutoML, cleanly differentiating this repo from the higher-ed AutoML series)*.
- **Text Methods Ladder (all `$0` local, open-source):**
  1. Text Metadata & Missingness Stats (zero NLP)
  2. TF-IDF (1–2 grams) + Out-of-Fold Linear Stacking
  3. TF-IDF + `TruncatedSVD` (20–30 components)
  4. `all-MiniLM-L6-v2` Dense Sentence Embeddings (cached locally on CPU/Apple Silicon)
- **Data Engine:** **`polars`** (primary ETL, streaming NDJSON parsing, and point-in-time rolling/`join_asof` feature engineering; lightweight `.to_numpy()`/`.to_pandas()` handoff to `scikit-learn`/`skrub`/`LightGBM` where needed).
- **Repo Location:** `/Users/jasongoldfarb/dev/yelp-tabular-text-lab`.
- **Deliverable Format:** End-to-end DS lab repo + 3-part LinkedIn shareout series with 2-slide PDF carousels and executed notebooks.

---

## Methods & Validation Architecture

### 1. Strict Point-in-Time Boundary (`t = review.date`)
Yelp's static `business.json` and `user.json` tables contain **end-of-dataset snapshots** (`business.stars`, `business.review_count`, `user.average_stars`, `user.review_count`) computed through early 2022. Joining them onto historical reviews silently leaks years of future ratings.

```mermaid
flowchart LR
    Raw["5 Raw Yelp JSON Tables (Philly + Holdout Metro)"] --> Parse["Parse Nested JSON (attributes, hours, categories, checkins)"]
    Raw --> PIT["Point-in-Time Engine (strictly prior_date < t_anchor)"]
    Parse --> Anchor["Review Event Table (t = review.date, y = stars <= 2)"]
    PIT --> TabFeat["Tabular History (biz & user lag counts, neg rates, cold-start flags)"]
    PIT --> TextCorp["Prior Business Reviews & Tips (last N prior texts, date < t_anchor)"]
    Anchor --> Split["Splits: Train (Philly 2015-17) | Val (Philly 2018) | Test A (Philly 2019) | Test B (Philly 2020-21) | Test C (Holdout Metro 2019)"]
    TabFeat --> Split
    TextCorp --> TextLadder["4-Tier Text Ladder (fit strictly on Philly Train)"]
    Split --> Models["M0 LogReg | M1 Tabular LGBM | M1+Stats | M2a TF-IDF Stack | M2b TF-IDF SVD | M3 MiniLM Embeddings"]
    TextLadder --> Models
    Models --> Eval["Paired Bootstrap + Calibration (Brier/ECE) + Top-10% Lift + Cold-Start, Drift & Cross-City Slices"]
```

- **Explicitly Excluded (Leakage Audit):** Current review `text`, `useful/funny/cool` votes, and static snapshot fields (`business.stars`, `business.review_count`, `user.average_stars`, `user.review_count`).
- **Point-in-Time Reconstructed Features (`date < t_anchor`):**
  - *Business history:* expanding & rolling 90-day prior review count, prior mean stars, prior negative rate (`<= 2` stars), prior checkin count, prior tip count, `is_cold_start_biz`.
  - *User history:* expanding prior review count, prior mean stars, prior negative rate, tenure since `yelping_since`, `is_cold_start_user`.
  - *Static structural features (with explicit caveat):* parsed business categories, price tier, hours/open-late flags, local density proxies (avoiding raw Philly zip codes in features that shouldn't transfer, or auditing geo-feature transfer explicitly!).

### 2. Three-Axis Validation Design
- **Warm-up window (`< 2015`):** Used only to seed historical lag features so early training rows aren't artificially cold-start.
- **Train (`Philly 2015–2017`) → Validation (`Philly 2018`) → Three Distinct Holdouts:**
  - **Test A (`Philly 2019`):** In-metro, normal-regime chronological holdout.
  - **Test B (`Philly 2020–2021`):** In-metro, **temporal regime shift** (COVID-era drift & calibration decay).
  - **Test C (`Holdout Metro 2019`, configurable via `--holdout-metro`):** **Out-of-geography transfer test**—zero retraining, same calendar year, 100% unseen businesses. Directly tests whether `all-MiniLM-L6-v2` semantic embeddings generalize better across cities than Philly-fit TF-IDF n-grams!
- **Point-in-time hygiene note:** Yelp's static `business.stars` and `user.average_stars` snapshots are excluded by design (verified by automated unit tests) rather than serving as the headline story.

### 3. The 4-Tier Text-in-Tabular Modeling Ladder
All text transformers are fit **strictly on the Philly Train window** using each business's **prior** reviews/tips (`date < t_anchor`, e.g., last 20 prior texts):

| Model Tier | Features | What It Tests |
|---|---|---|
| **M0 — Linear Baseline** | Point-in-time tabular only (`L2 LogisticRegression`) | Simple interpretable floor |
| **M1 — Tabular GBDT** | Point-in-time tabular only (`LightGBM`) | Strong non-linear tabular baseline |
| **M1+ — Text Metadata** | `M1` + zero-NLP text stats (`has_prior_text`, char/word length, caps/exclamation ratio, prior tip count) | Does text *availability/length* capture most of the signal without NLP? |
| **M2a — TF-IDF + OOF Stack** | `M1` + out-of-fold calibrated probability from `TF-IDF (1–2 grams) + L2 LogReg` trained on prior business text | Preserves sparse high-signal complaint words without SVD compression loss |
| **M2b — TF-IDF + SVD** | `M1` + top 20–30 `TruncatedSVD` components of prior business TF-IDF | Classic dense compression baseline |
| **M3 — Dense Embeddings** | `M1` + mean-pooled `all-MiniLM-L6-v2` embeddings of recent prior reviews (via OOF Ridge/LogReg stack) | Tests whether semantic embeddings beat TF-IDF in-city *and* cross-city (`Test C`) |

### 4. Evaluation Metrics & Error Slicing
- **Global Metrics:** ROC-AUC, PR-AUC (Average Precision), Brier Score, Expected Calibration Error (ECE), and **Top-10% Operational Precision / Lift**.
- **Inference:** 5,000 paired bootstrap draws comparing every text tier against `M1` (`M1+ - M1`, `M2a - M1`, `M2b - M1`, `M3 - M1`) with 95% CIs, plus business-clustered bootstrap check.
- **Part 3 Slices (strictly aggregated, no named businesses):**
  - **Two-sided cold start:** Cold-start business (`0` prior reviews) vs. low-history (`1–9`) vs. established (`10+`), crossed with cold-start vs. repeat user.
  - **Temporal drift (`Test A` vs. `Test B`):** Ranking stability (ROC-AUC) vs. probability calibration decay (ECE/Brier).
  - **Cross-city transfer (`Test A` vs. `Test C`):** Does TF-IDF degrade more than `all-MiniLM-L6-v2` when Philly-specific vocabulary disappears?

---

## 3-Part LinkedIn Shareout Blueprint

| Part | Working Focus | 2-Slide Carousel Concept |
|---|---|---|
| **Part 1** | **EDA & Relational Merge Walkthrough: 5 Raw Yelp Tables to a Modeling Frame** (1. Profile all 5 raw JSON tables—schemas, nested fields, date spans, missingness. 2. Walk through how they join and aggregate to 1 row per review without fan-out or snapshot leakage. 3. Surface whatever stands out in the real data—base-rate shifts over time, category/price mix, text length & coverage, and cold-start rates—before modeling.) | Slide 1: 5-table relational merge & aggregation map (keys, cardinality, point-in-time boundary). Slide 2: Headline EDA findings from the real Philadelphia slice (base rate over time / cold-start & text coverage). |
| **Part 2** | **4 Ways to Put Text into `LightGBM` (From Zero NLP to Embeddings)** (Hands-on practitioner playbook comparing `Text Stats`, `TF-IDF + OOF Stack`, `TF-IDF + SVD`, and `all-MiniLM-L6-v2` Embeddings against a strong tabular `LightGBM` baseline—weighing lift, calibration, and runtime/complexity.) | Slide 1: 4-tier text ladder (runtime & complexity vs. lift over Tabular `LightGBM`). Slide 2: Paired bootstrap 95% CIs + top complaint signals learned by text models. |
| **Part 3** | **Same Model, Next Year, Different City (Zero-Retrain Stress Test)** (Shipping Philly-trained models with zero retraining to `2020–21` and an unseen `--holdout-metro` city: testing whether `MiniLM` semantic embeddings travel better than Philly-fit TF-IDF, plus top-10% triage lift and an open "test your own city" repo challenge.) | Slide 1: Philly `2019` vs. Philly `2020–21` vs. Unseen City across text tiers. Slide 2: Cold-start lift & top-10% operational triage curve. |

---

## Proposed New Repository Structure (`/Users/jasongoldfarb/dev/yelp-tabular-text-lab`)

- #### [NEW] `.gitignore` & `README.md`
  `.gitignore` excludes `data/raw/` (Yelp JSON archive) and `data/local/` (row-level metro `.parquet` tables & cached embeddings) so raw Yelp data never enters git. `README.md` includes step-by-step instructions for users to accept Yelp's terms at `yelp.com/dataset`, place the files in `data/raw/`, and run `yelp-lab build --metro Philadelphia --holdout-metro <city>`.
- #### [NEW] `pyproject.toml`
  Python 3.10+ managed with `uv` (`polars`, `pyarrow`, `scikit-learn`, `skrub`, `lightgbm`, `matplotlib`, optional `embeddings` extra for `sentence-transformers`, `pytest`, `ruff`).
- #### [NEW] `src/yelp_lab/build.py`
  Streaming `polars` NDJSON metro extractor (Philly + configurable Holdout Metro) + nested attribute/hours/checkin parser + SHA-256 manifest.
- #### [NEW] `src/yelp_lab/point_in_time.py`
  Strict `prior_date < t_anchor` expanding/rolling business & user feature engine in `polars` (`over()` / `join_asof` / `rolling_*_by`) + prior-text window builder.
- #### [NEW] `src/yelp_lab/text_features.py`
  Modular implementations of Tier 1 (`Text Stats`), Tier 2a (`TF-IDF OOF Stack`), Tier 2b (`TF-IDF + SVD`), and Tier 3 (`all-MiniLM-L6-v2` encoded once per unique review and cached locally in `data/local/`, then rolling-averaged per business).
- #### [NEW] `src/yelp_lab/benchmark.py`
  Trains `M0`–`M3` on Philly Train; scores `Test A` (Philly 2019), `Test B` (Philly 2020–21), and `Test C` (Holdout Metro 2019); exports anonymized prediction tables with SHA-256 checksums.
- #### [NEW] `src/yelp_lab/evaluation.py`
  Reproducible `--eval-only` suite for global metrics, 5,000 paired bootstraps, calibration, top-10% lift, cold-start, drift, and cross-city slices.
- #### [NEW] `src/yelp_lab/carousels.py`
  Generates matching 2-slide 8×10 portrait PDF carousels for Parts 1–3 from frozen aggregate CSVs.
- #### [NEW] `notebooks/part1_yelp_eda_and_joins.ipynb`, `notebooks/part2_text_in_tabular_lab.ipynb`, `notebooks/part3_generalization_stress_test.ipynb` & `docs/posts/post_01..03_draft.md`
- #### [NEW] `tests/test_point_in_time.py`, `tests/test_text_features.py`, `tests/test_evaluation.py`, `tests/test_privacy_and_posts.py`
- #### [NEW] `.github/workflows/ci.yml`

---

## Open-Source Building Blocks (Lean on Existing Work)

> [!NOTE]
> Verify each library's current API and version against its docs before building; these mappings come from research, not from running the code. Custom code is reserved for what libraries don't cover (out-of-fold TF-IDF stack, business-level prior-text windows, paired/clustered bootstraps).

| Pipeline Stage | Open-Source Tool | Use |
|---|---|---|
| **TF-IDF + SVD text tier (M2b)** | `skrub` (`TableVectorizer`, `StringEncoder`) | TF-IDF + SVD inside a scikit-learn pipeline with minimal custom code |
| **Dense embedding tier (M3)** | `skrub` (`TextEncoder`; confirm class name in docs) and/or `sentence-transformers` (`all-MiniLM-L6-v2`) | Pretrained sentence embeddings, run locally at $0 |
| **Point-in-time history features** | `featuretools` (`cutoff_time`) vs. `pandas.merge_asof` / `polars.join_asof` | Benchmark both in Part 1; the comparison itself may be a finding |
| **Point-in-time concept reference** | `Feast` docs | Reference for point-in-time correctness, not a dependency |
| **Text-in-tabular prior art** | AutoGluon multimodal tabular+text benchmark work | Cite as prior art and context for the M1+/M2/M3 comparison |
| **Yelp parsing reference** | `Yelp/dataset-examples` (archived; `json_to_csv_converter`) | Ideas only; code is old, so write a modern streaming parser |
| **Metrics & calibration** | `scikit-learn` | ROC-AUC, PR-AUC, Brier, calibration curves |
| **Bootstrap baseline** | `scipy.stats.bootstrap` | Starting point; paired and business-clustered resampling stays custom |
| **Optional extras** | `evidently` (drift reports), `shap` (complaint-signal slide) | Only if they add clarity to Part 3 |

**Default approach:** `skrub` as the text-encoder layer; custom code only where control is needed. Credit all libraries and prior art in a README "Prior art and tools" section.

**Kaggle scope note:** Kaggle tabular+text competitions and Yelp notebooks are background reading only. They use different data or a different task, so there is no code reuse, no comparison against them, and no extra plan tasks. At most, the README may include one optional sentence noting that TF-IDF plus out-of-fold linear stacking is a common pattern in tabular+text competitions. Out-of-fold discipline for text models is already enforced by the text fit-boundary test in the Verification Plan.

---

## Verification Plan

### Automated Tests (Synthetic Fixtures — No Raw Yelp Data Required in CI)
1. **Point-in-Time Invariance Test (`tests/test_point_in_time.py`):** Perturbing any future review's `stars` or `text` (`t_future >= t_anchor`) must produce **bitwise-identical** tabular and text features for `t_anchor`.
2. **Text Fit-Boundary Test (`tests/test_text_features.py`):** Verify TF-IDF vocabulary, SVD projections, and OOF linear stacker are fit exclusively on Philly Train rows with zero validation/test/holdout-metro leakage.
3. **Cross-Metro Schema Test (`tests/test_build.py`):** Verify features produced for the Holdout Metro match Philly's schema cleanly with zero metro-specific ID leakage.
4. **Evaluation & Guardrail Tests (`tests/test_evaluation.py`, `tests/test_privacy_and_posts.py`):** Verify paired bootstrap CIs, top-$k$ tie handling, zero raw business names / `business_id`s in aggregate CSVs & notebook outputs, and `< 3,000` char / zero em-dash LinkedIn drafts.
