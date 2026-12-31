# Methods, Feature Families, and Trade-Offs

This guide explains **why** each tabular feature family, text transformation, and evaluation guardrail in `yelp-tabular-text-lab` was chosen. It is intentionally methodology-first and contains **no Yelp data or derived dataset summaries**: run the local CLI pipeline described in [`README.md`](../README.md#running-locally-on-your-own-yelp-open-dataset-download) to generate metrics and charts on your own copy of the Yelp Open Dataset.

---

## 1. Quick-Reference Comparison

| Tier / Method | What It Does | Relative Compute | Pros | Cons / Watch-Outs |
|---|---|---|---|---|
| **`M0`** L2 `LogisticRegression` | Linear baseline on `57` point-in-time tabular features | Low | Fast, simple floor, interpretable coefficients | Misses non-linear interactions; weaker calibration under drift |
| **`M1`** `LightGBM` (No Text) | Gradient-boosted trees on `57` point-in-time tabular features | Low | Strong non-linear tabular baseline; transparent drivers; city-agnostic features | Probabilities can drift under base-rate shifts without recalibration |
| **`M1+`** `M1` + Text Stats | Adds `9` zero-NLP length/punctuation/count features | Minimal | Zero NLP dependencies; cheap availability control | Often redundant with star-rating history; may add split noise |
| **`M2b`** `M1` + `skrub` TF-IDF + SVD | Unsupervised `30`-dim `TruncatedSVD` over word 1–2 grams via `skrub.StringEncoder` | Moderate | Low-friction dense drop-in for tree models | Unsupervised compression can blur sharp complaint words and hurt calibration |
| **`M2a`** `M1` + TF-IDF OOF Stack | Supervised TF-IDF (1–2g) + `5`-fold `GroupKFold` L2 `LogisticRegression` (`prob` + `logit`) | Moderate | Much faster than neural encoding; transparent term weights | `min_df` counts reviews, not distinct businesses, allowing local-token memorization |
| **`M3`** `M1` + `MiniLM` OOF Stack | Mean-pooled `all-MiniLM-L6-v2` embeddings (`384`-dim) + `5`-fold `GroupKFold` L2 `LogisticRegression` (`prob` + `logit`) | High one-time encode (cached) | Captures semantic meaning rather than local vocabulary | One-time encoding cost; less word-level interpretability than TF-IDF |
| **`M3+`** Combined Stack | `M1` + `M1+` + `M2a` + `M3` | Highest | Upper-bound check combining sparse and dense signals | Maintains two text pipelines for marginal complexity overhead |

---

## 2. How Prior Text Flows Into `LightGBM`

```mermaid
flowchart LR
    Prior["Strictly Prior Business History (ts < review.date: last 20 reviews + 10 tips)"]
    Tab["57 Point-in-Time Tabular Features (6 families)"]
    M1p["M1+: 9 Zero-NLP Text Stats"]
    M2b["M2b: skrub StringEncoder (TF-IDF + 30d SVD)"]
    M2a["M2a: TF-IDF 1-2g (5-fold GroupKFold OOF prob + logit)"]
    M3["M3: all-MiniLM-L6-v2 Mean-Pool (5-fold GroupKFold OOF prob + logit)"]
    LGBM["LightGBM Classifier (fit on primary Train)"]

    Prior --> M1p --> LGBM
    Prior --> M2b --> LGBM
    Prior --> M2a --> LGBM
    Prior -->|"last 20 prior reviews"| M3 --> LGBM
    Tab --> LGBM
```

All text transformers, vectorizers, and out-of-fold linear stackers are fit **strictly on the primary Train split (`2015-2017`)**. Rows with no prior text keep `NaN` for the stacked text outputs so `LightGBM` learns missingness natively.

---

## 3. Tabular & Point-in-Time Attribute Creation (`57` Features)

The tabular baseline combines `34` static business structural features and `23` strictly point-in-time dynamic features (`prior_ts < review_ts`). For the exact column list and Polars implementation, see [`STATIC_BUSINESS_MODEL_FEATURES`](../src/yelp_lab/point_in_time.py) and [`PIT_DYNAMIC_MODEL_FEATURES`](../src/yelp_lab/point_in_time.py).

1. **Business Long-Run Reputation (expanding prior history)**
   - Captures cumulative review volume, prior average stars, prior negative rate, cumulative check-ins and tips, days since first/previous review, and `is_cold_start_biz`.
   - *Pros:* Fast to compute in `polars` and transfers cleanly across cities.
   - *Cons:* Sparse or empty for brand-new businesses.

2. **Business 90-Day Momentum (rolling `[t - 90d, t)` window)**
   - Separates recent service deterioration or turnaround from lifetime reputation (90-day review count, mean stars, negative rate, check-ins, and tips).
   - *Pros:* Responsive to recent operational shifts without leaking future events.
   - *Cons:* Noisier for low-volume businesses, where 90-day counts can be zero or one.

3. **Reviewer History (expanding prior history)**
   - Tracks the reviewer's prior review count, average stars, negative rate, tenure, days since previous review, and `is_cold_start_user`.
   - *Pros:* Captures baseline reviewer strictness and distinguishes first-time from repeat reviewers.
   - *Cons:* Empty for first-time reviewers with zero prior reviews.

4. **Parsed Business Attributes & Structural Missingness (static JSON)**
   - Extracts nested Yelp `attributes`, `hours`, and `categories` into structured flags (`price_range`, `has_price_range`, dining/service booleans, `alcohol`, `wifi`, parking, schedule hours, `primary_category`, and top-level category indicators).
   - *Pros:* Works even on double cold-start rows with zero prior history; city-agnostic.
   - *Cons:* Missingness is often **not** random across categories (e.g., non-dining categories frequently omit price-tier tags). Preserving explicit flags like `has_price_range` prevents blind imputation from erasing that signal.

5. **Local Density Proxies (static, geo-anonymized)**
   - Uses `postal_business_density` and `postal_same_primary_cat_density` as city-agnostic competition proxies.
   - *Pros:* Preserves local commercial density without encoding raw zip codes, city/state strings, or latitude/longitude coordinates that break under zero-retrain transfer.
   - *Cons:* Postal boundaries vary in area and population density across metros.

6. **Event Calendar (timestamp-derived)**
   - `review_month`, `review_dow`, `review_hour`, and `review_is_weekend`.
   - *Pros:* Zero leakage and free to compute.
   - *Cons:* Reflects review-posting time rather than visit time, so it acts as a mild behavioral proxy rather than true store-traffic timing.

> [!IMPORTANT]
> **Explicitly excluded fields (leakage hygiene):** Yelp's static `business.json` and `user.json` tables contain end-of-dataset snapshots (`business.stars`, `business.review_count`, `user.average_stars`, `user.review_count`). All four, plus current-event fields (`review.text`, `useful`, `funny`, `cool`), are excluded from every model to block future leakage.

### Known Dataset & Parsing Notes (Frozen for Published Metric Parity)

Two upstream Yelp `business.json` quirks are intentionally documented and left frozen so results stay bitwise-reproducible against published runs:

- **`Alcohol` parsing (`"u'none'"` / `"'none'"`):** Yelp's nested `attributes.Alcohol` field stores `"none"` using Python-2 quoted strings (`"u'none'"` or `"'none'"`). `_clean_yelp_scalar` strips quotes and normalizes any `"none"` token to missing, which collapses explicit `"none"` into `"unknown"` alongside missing values. This is non-blocking for model ranking (`alcohol` sits outside the top-20 `LightGBM` split-gain features).
- **Static `business.json` snapshot limitations (`is_open`, attributes, postal densities):** Yelp's `business.json` table does not carry historical attribute-change or closure timestamps. Consequently, `is_open` (~2022 end-of-dataset open/closed flag), static parsed business attributes/hours/categories, and metro-wide postal-code business densities (`postal_business_density`, `postal_same_primary_cat_density`) are included in `STATIC_BUSINESS_MODEL_FEATURES` as known schema limitations (`is_open` sits outside the top-20 `LightGBM` split-gain features).

---

## 4. Text Transformation Ladder

Implemented in [`src/yelp_lab/text_features.py`](../src/yelp_lab/text_features.py), all text tiers summarize strictly prior business text (up to `20` prior reviews and, for `M1+`/`M2a`/`M2b`, up to `10` prior tips).

### `M1+` — Zero-NLP Text Metadata & Missingness Stats (`9` features)
- **What it does:** Precomputes scalar document stats (`TEXT_METADATA_FEATURES` in [`point_in_time.py`](../src/yelp_lab/point_in_time.py)): prior text availability, review/tip text counts, total and mean char/word lengths, uppercase ratio, and exclamation ratio.
- **Pros:** Instant runtime, zero NLP libraries, trivial to explain and maintain.
- **Cons:** Length and punctuation correlate weakly with polarity once historical star ratings are already in the model.

### `M2b` — Compressed TF-IDF + 30d SVD (`skrub.StringEncoder`)
- **What it does:** Applies `skrub.StringEncoder(n_components=30, vectorizer="tfidf", analyzer="word", ngram_range=(1, 2), stop_words="english")` to unique prior documents, pools them to each review anchor via sparse matrix multiplication, and feeds all 30 dense components directly into `LightGBM`.
- **Pros:** Easy tabular-pipeline integration with minimal custom code; compact fixed width.
- **Cons:** Unsupervised SVD optimizes total text variance rather than target signal, blurring sharp complaint terms and adding noisy columns for tree splits.

### `M2a` — TF-IDF (1–2 grams) + Business-Grouped OOF Linear Stack
- **What it does:** Fits `TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, min_df=20, sublinear_tf=True, stop_words="english")` once across all unique prior documents referenced by the primary Train split (within-Train IDF only; zero Val/Test/Holdout leakage), pools prior reviews and tips with an L2-normalized sparse CSR matrix, and fits a `5`-fold `GroupKFold(by=business_id)` L2 `LogisticRegression` (`C=1.0`) strictly inside each fold to produce `prob` and `logit` meta-features.
- **Pros:** Preserves high-signal sparse n-grams; faster than neural encoding; directly inspectable term weights.
- **Cons:** Because `min_df=20` counts **reviews** rather than distinct **businesses**, high-volume local businesses can push city-specific tokens into the top weights and hurt cross-city transfer. Note also that unsupervised TF-IDF IDF weights are estimated across the full Train corpus rather than refit per OOF fold (a standard fast approximation; supervised linear weights remain strictly out-of-fold by `business_id`).

### `M3` — Local Sentence Embeddings (`all-MiniLM-L6-v2`) + Business-Grouped OOF Stack
- **What it does:** Encodes each unique prior review once using `sentence-transformers/all-MiniLM-L6-v2` (`384`-dim, L2-normalized, cached locally as `float16`), mean-pools up to `20` prior reviews per anchor, and fits the same `5`-fold `GroupKFold(by=business_id)` L2 `LogisticRegression` (`C=1.0`) to produce `prob` and `logit` meta-features.
- **Pros:** Encodes semantic meaning rather than exact local phrases; designed to resist vocabulary shift across time and unseen cities.
- **Cons:** Highest one-time encoding cost (cached locally afterward for reuse); harder to audit than a ranked n-gram table.

### `M3+` — Combined Stack (`M1` + `M1+` + `M2a` + `M3`)
- **What it does:** Feeds `M1`'s tabular features alongside text stats, TF-IDF OOF scores, and MiniLM OOF scores into one `LightGBM` model.
- **Pros:** Checks whether sparse exact-word signals and dense semantic vectors are complementary.
- **Cons:** Adds pipeline complexity and maintenance overhead to serve both a vectorizer and an embedding cache.

---

## 5. Engineering & Evaluation Guardrails

- **Why `GroupKFold(by=business_id)` for OOF stacking:** With random K-fold, the same business appears in both training and validation folds. A linear text model then memorizes business identity through recurring words and overstates text lift when stacked into `LightGBM`.
- **Why encode-once + sparse CSR pooling (`M @ X_unique`):** Concatenating up to `20` prior reviews per row across large anchor tables causes RAM spikes and slow vectorization. Encoding each unique document once (after deduplicating by document ID) and multiplying by a normalized CSR incidence matrix keeps memory bounded and speeds up pooling.
- **Why `5,000` business-clustered bootstrap draws:** Reviews from the same high-volume business are correlated. Resampling at the business level produces wider, honest confidence intervals alongside standard row-paired bootstraps.
- **Public term hygiene:** `PUBLIC_TERM_BLOCKLIST` is intentionally kept empty in tracked source code (enforced by [`tests/test_privacy_and_posts.py`](../tests/test_privacy_and_posts.py) so no real business names or slang live in git). Supply city-specific, branded, or sensitive terms locally via `TfidfOOFStacker.extract_top_terms(exclude_terms=...)` before sharing local term tables or visuals.

---

## 6. Scope, Other Approaches & Recommended Follow-Up Experiments

Many other valid ways exist to bring unstructured text into tabular modeling—such as **LLM APIs / zero-shot prompting**, **fine-tuned transformers** (e.g., DeBERTa/RoBERTa), **AutoML multimodal frameworks**, or **raw geospatial features**. This lab intentionally stayed focused on the ladder above given three constraints:

- **`$0` local reproducibility** on a single laptop without API keys or cloud GPUs.
- **Strict zero-retrain cross-city transfer** (ruling out city-specific zip codes, coordinates, or business IDs).
- **Clean attribution of text lift** on top of a strong, controlled `LightGBM` baseline.

Two follow-up experiments worth testing locally before reaching for heavier models:

1. **Cheap post-hoc recalibration on `M1`:** When ranking holds up under shift but calibration error (ECE) rises, refitting a lightweight calibrator (e.g., Platt scaling or isotonic regression) on recent data can recover probability accuracy at near-zero cost.
2. **Business-level document frequency filtering for TF-IDF:** Requiring n-grams to appear across at least *N distinct businesses* (not just `20` reviews) can reduce local memorization and test whether sparse TF-IDF transfers more evenly across cities.
