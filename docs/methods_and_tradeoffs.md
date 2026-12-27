# Methods, Feature Families, and Trade-Offs

This guide explains **why** each tabular feature family, text transformation, and evaluation guardrail in `yelp-tabular-text-lab` was chosen. It is intentionally rationale-first: for full decimal tables across all four holdouts (`Philadelphia 2019`, `Philadelphia 2020-2021 COVID`, `Tampa 2019`, and `Tucson 2019`), see [`README.md`](../README.md#headline-results--model-choice) and the frozen aggregate CSVs in [`results/`](../results/).

---

## 1. Quick-Reference Comparison

| Tier / Method | What It Does | Compute Cost | Pros | Cons / Watch-Outs | Outcome Across All 4 Holdouts |
|---|---|---|---|---|---|
| **`M0`** L2 `LogisticRegression` | Linear baseline on `57` point-in-time tabular features | Seconds (`~11s`) | Fast, simple floor, interpretable coefficients | Misses non-linear interactions; weak calibration under drift | Consistently trailed `M1` across every holdout |
| **`M1`** `LightGBM` (No Text) | Gradient-boosted trees on `57` point-in-time tabular features | Seconds (`~8s`) | Strongest leap per second; transparent drivers; transfers cleanly across cities | Probabilities drifted under COVID base-rate shift | **Default winner for driver analysis** (~99% of best top-10% triage precision in all 4 holdouts) |
| **`M1+`** `M1` + Text Stats | Adds `9` zero-NLP length/punctuation/count features | Milliseconds | Zero NLP dependencies; cheap availability check | Redundant with star-rating history; adds split noise | Slipped slightly below `M1` on ranking in all 4 holdouts |
| **`M2b`** `M1` + `skrub` TF-IDF + SVD | Unsupervised `30`-dim `TruncatedSVD` over word 1–2 grams via `skrub.StringEncoder` | Moderate (`~3.5m`) | Low-friction dense drop-in for tree models | Compression blurs sharp complaint words; unsupervised components are hard to read | Lagged `M1` on ranking and worsened calibration (ECE) in all 4 holdouts |
| **`M2a`** `M1` + TF-IDF OOF Stack | Supervised TF-IDF (1–2g) + `5`-fold `GroupKFold` L2 `LogisticRegression` (`prob` + `logit`) | Moderate (`~11m`) | ~8x faster than MiniLM; transparent term weights; strong in-city | `min_df=20` counts reviews, not distinct businesses, allowing local-token memorization | Tied `M3` in Philly `2019` and Tucson `2019`; trailed `M3` in COVID and lost significance in Tampa |
| **`M3`** `M1` + `MiniLM` OOF Stack | Mean-pooled `all-MiniLM-L6-v2` embeddings (`384`-dim) + `5`-fold `GroupKFold` L2 `LogisticRegression` (`prob` + `logit`) | High one-time encode (`~87m` Philly MPS, cached) | Captures meaning rather than local vocabulary; best calibration | One-time encode cost; less word-level interpretability than TF-IDF | **Most consistent transfer model:** only text tier statistically significant on PR-AUC with lowest ECE in all 4 holdouts |
| **`M3+`** Combined Stack | `M1` + `M1+` + `M2a` + `M3` | Highest (`~98m`) | Useful upper-bound check combining sparse and dense signals | Maintains two text pipelines for marginal lift over `M3` | Smallest-order ceiling gain; rarely worth the added complexity |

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
    LGBM["LightGBM Classifier (fit on Philly 2015-2017)"]

    Prior --> M1p --> LGBM
    Prior --> M2b --> LGBM
    Prior --> M2a --> LGBM
    Prior -->|"last 20 prior reviews"| M3 --> LGBM
    Tab --> LGBM
```

All text transformers, vectorizers, and out-of-fold linear stackers are fit **strictly on Philadelphia Train (`2015-2017`)**. Rows with no prior text keep `NaN` for the stacked text outputs so `LightGBM` learns missingness natively.

---

## 3. Tabular & Point-in-Time Attribute Creation (`57` Features)

The tabular baseline combines `34` static business structural features and `23` strictly point-in-time dynamic features (`prior_ts < review_ts`). For the exact column list and Polars implementation, see [`STATIC_BUSINESS_MODEL_FEATURES`](../src/yelp_lab/point_in_time.py) and [`PIT_DYNAMIC_MODEL_FEATURES`](../src/yelp_lab/point_in_time.py).

1. **Business Long-Run Reputation (expanding prior history)**
   - Captures cumulative review volume, prior average stars, prior negative rate, cumulative check-ins and tips, days since first/previous review, and `is_cold_start_biz`.
   - *Pros:* Strongest predictive family by gain share (`biz_prior_mean_stars` and `biz_prior_neg_rate` lead `M1`), fast to compute in `polars`, transfers cleanly across cities.
   - *Cons:* Sparse or empty for brand-new businesses.

2. **Business 90-Day Momentum (rolling `[t - 90d, t)` window)**
   - Separates recent service deterioration or turnaround from lifetime reputation (90-day review count, mean stars, negative rate, check-ins, and tips).
   - *Pros:* Responsive to recent operational shifts without leaking future events.
   - *Cons:* Noisier for low-volume businesses, where 90-day counts can be zero or one.

3. **Reviewer History (expanding prior history)**
   - Tracks the reviewer's prior review count, average stars, negative rate, tenure, days since previous review, and `is_cold_start_user`.
   - *Pros:* Captures baseline reviewer strictness and the strong cold-start pattern (first-time reviewers are nearly 2x as negative as repeat reviewers in Philadelphia).
   - *Cons:* Empty for the ~32%–37% of reviews written by first-time reviewers.

4. **Parsed Business Attributes & Structural Missingness (static JSON)**
   - Extracts nested Yelp `attributes`, `hours`, and `categories` into structured flags (`price_range`, `has_price_range`, dining/service booleans, `alcohol`, `wifi`, parking, schedule hours, `primary_category`, and 8 top-level category indicators).
   - *Pros:* Works even on double cold-start rows with zero prior history; city-agnostic.
   - *Cons:* Missingness is **not** random. Yelp's `$`–`$$$$` price tags cover everyday dining and retail, leaving higher-stakes services like Automotive and Home Services in the missing bucket (jumping to ~29% negative in Philadelphia). Preserving explicit flags like `has_price_range` prevents blind imputation from erasing that signal.

5. **Local Density Proxies (static, geo-anonymized)**
   - Uses `postal_business_density` and `postal_same_primary_cat_density` as city-agnostic competition proxies.
   - *Pros:* Preserves local commercial density without encoding raw zip codes, city/state strings, or latitude/longitude coordinates that break under zero-retrain transfer.
   - *Cons:* Postal boundaries vary in area and population density across metros.

6. **Event Calendar (timestamp-derived)**
   - `review_month`, `review_dow`, `review_hour`, and `review_is_weekend`.
   - *Pros:* Zero leakage and free to compute.
   - *Cons:* Reflects review-posting time rather than visit time, so it acts as a mild behavioral proxy rather than true store-traffic timing.

> [!IMPORTANT]
> **Explicitly excluded fields (leakage hygiene):** Yelp's static `business.json` and `user.json` tables contain end-of-dataset (`~2022`) snapshots (`business.stars`, `business.review_count`, `user.average_stars`, `user.review_count`). All four, plus current-event fields (`review.text`, `useful`, `funny`, `cool`), are excluded from every model. On a 2015 Philadelphia review, joining static `business.stars` leaks a median of `119` future reviews.

---

## 4. Text Transformation Ladder

Implemented in [`src/yelp_lab/text_features.py`](../src/yelp_lab/text_features.py), all text tiers summarize strictly prior business text (up to `20` prior reviews and, for `M1+`/`M2a`/`M2b`, up to `10` prior tips).

### `M1+` — Zero-NLP Text Metadata & Missingness Stats (`9` features)
- **What it does:** Precomputes scalar document stats (`TEXT_METADATA_FEATURES` in [`point_in_time.py`](../src/yelp_lab/point_in_time.py)): prior text availability, review/tip text counts, total and mean char/word lengths, uppercase ratio, and exclamation ratio.
- **Pros:** Instant runtime, zero NLP libraries, trivial to explain and maintain.
- **Cons:** Length and punctuation correlate weakly with polarity once historical star ratings are already in the model.
- **Outcome:** Slightly trailed `M1` on ranking across all four holdouts; useful mainly as a negative control showing availability/length alone does not explain text lift.

### `M2b` — Compressed TF-IDF + 30d SVD (`skrub.StringEncoder`)
- **What it does:** Applies `skrub.StringEncoder(n_components=30, vectorizer="tfidf", analyzer="word", ngram_range=(1, 2), stop_words="english")` to unique prior documents, pools them to each review anchor via sparse matrix multiplication, and feeds all 30 dense components directly into `LightGBM`.
- **Pros:** Easy tabular-pipeline integration with minimal custom code; compact fixed width.
- **Cons:** Unsupervised SVD optimizes total text variance rather than negative-review signal, blurring sharp complaint terms (`worst`, `scam`, `dirty`) and adding 30 noisy columns for tree splits.
- **Outcome:** Lagged `M1` on ranking and noticeably worsened calibration (ECE) across all four holdouts.

### `M2a` — TF-IDF (1–2 grams) + Business-Grouped OOF Linear Stack
- **What it does:** Fits `TfidfVectorizer(ngram_range=(1, 2), max_features=50_000, min_df=20, sublinear_tf=True, stop_words="english")` on unique Train prior documents, pools prior reviews and tips with an L2-normalized sparse CSR matrix, and fits a `5`-fold `GroupKFold(by=business_id)` L2 `LogisticRegression` (`C=1.0`) to produce `prob` and `logit` meta-features.
- **Pros:** Preserves high-signal sparse n-grams; ~8x faster than local MiniLM encoding; directly inspectable term weights.
- **Cons:** Because `min_df=20` counts **reviews** rather than distinct **businesses**, a few heavily reviewed local spots can push city-specific tokens (`ppa`, `amish`, `rocky`) into the top weights.
- **Outcome:** Tied `M3` inside Philadelphia `2019` and in Tucson `2019`, but trailed `M3` under COVID drift and lost business-clustered significance in Tampa `2019`. Cross-city transfer is therefore inconsistent when context-specific vocabulary leaks into the weights.

### `M3` — Local Sentence Embeddings (`all-MiniLM-L6-v2`) + Business-Grouped OOF Stack
- **What it does:** Encodes each unique prior review once using `sentence-transformers/all-MiniLM-L6-v2` (`384`-dim, L2-normalized, cached locally as `float16`), mean-pools up to `20` prior reviews per anchor, and fits the same `5`-fold `GroupKFold(by=business_id)` L2 `LogisticRegression` (`C=1.0`) to produce `prob` and `logit` meta-features.
- **Pros:** Encodes semantic meaning rather than exact local phrases; resists both vocabulary shift and unfamiliar cities; consistently improves probability calibration.
- **Cons:** Highest one-time compute cost (`~87` minutes to encode Philadelphia's unique prior reviews on Apple Silicon MPS, though cached afterward for reuse); harder to audit than a ranked n-gram table.
- **Outcome:** The only text representation that stayed statistically significant (business-clustered PR-AUC) and achieved the **lowest ECE** across all four holdouts (`Philadelphia 2019`, `COVID 2020-2021`, `Tampa 2019`, and `Tucson 2019`).

### `M3+` — Combined Stack (`M1` + `M1+` + `M2a` + `M3`)
- **What it does:** Feeds `M1`'s tabular features alongside text stats, TF-IDF OOF scores, and MiniLM OOF scores into one `LightGBM` model.
- **Pros:** Checks whether sparse exact-word signals and dense semantic vectors are complementary.
- **Cons:** Adds pipeline complexity and maintenance overhead to serve both a vectorizer and an embedding cache.
- **Outcome:** Delivered a modest upper-bound bump over `M3` alone, confirming mild complementarity without changing the practical model choice.

---

## 5. Engineering & Evaluation Guardrails

- **Why `GroupKFold(by=business_id)` for OOF stacking:** With random K-fold, the same business appears in both training and validation folds. A linear text model then memorizes business identity through recurring words and overstates text lift when stacked into `LightGBM`.
- **Why encode-once + sparse CSR pooling (`M @ X_unique`):** Concatenating up to `20` prior reviews per row across hundreds of thousands of anchors blows up RAM and stalls vectorization. Encoding each unique document once and multiplying by a normalized CSR incidence matrix cut `M2a`'s Train matrix build from a 9+ minute stall to `~70s` (and uncovered `13` duplicate raw Yelp tip rows along the way).
- **Why `5,000` business-clustered bootstrap draws:** Reviews from the same high-volume business are correlated. Resampling at the business level produces wider, honest confidence intervals alongside standard row-paired bootstraps.
- **Public term hygiene:** `PUBLIC_TERM_BLOCKLIST` (enforced in CI via [`tests/test_privacy_and_posts.py`](../tests/test_privacy_and_posts.py)) removes derogatory slang and named local businesses/brands from exported term tables and charts.

---

## 6. Scope, Other Approaches & What I'd Test Next

Many other valid ways exist to bring unstructured text into tabular modeling—such as **LLM APIs / zero-shot prompting**, **fine-tuned transformers** (e.g., DeBERTa/RoBERTa), **AutoML multimodal frameworks**, or **raw geospatial features**. This lab intentionally stayed focused on the ladder above given three constraints:

- **`$0` local reproducibility** on a single laptop without API keys or cloud GPUs.
- **Strict zero-retrain cross-city transfer** (ruling out city-specific zip codes, coordinates, or business IDs).
- **Clean attribution of text lift** on top of a strong, controlled `LightGBM` baseline.

### Practical Takeaway & Next Experiments

If I were choosing a model today, I would default to **no-text `LightGBM` (`M1`)** for exploratory driver analysis and fast iteration, and pay for cached **`MiniLM` embeddings (`M3`)** only when scoring across behavioral shifts, unseen cities, or calibration-sensitive triage workflows.

Two follow-up experiments I did **not** run here—and would test before reaching for heavier models—are:

1. **Cheap post-hoc recalibration on `M1`:** Because `M1`'s ranking held up under COVID while its ECE nearly doubled, refitting a simple probability calibrator (e.g., Platt scaling or isotonic regression) on recent data may recover much of the drift gap at near-zero cost.
2. **Business-level document frequency filtering for TF-IDF:** Requiring n-grams to appear across at least *N distinct businesses* (not just `20` reviews) could strip local memorization and test whether TF-IDF's cross-city reliability closes the gap with `MiniLM`.
