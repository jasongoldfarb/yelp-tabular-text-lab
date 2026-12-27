Most tabular ML tutorials start with a single clean CSV. Real applied data science rarely does.

To build a domain-agnostic benchmark for tabular + text ML, I started from the 5 raw NDJSON tables in the Yelp Open Dataset (8.65 GB uncompressed: 6.99M reviews, 1.99M users, 150K businesses, 909K tips, and 132K check-in rows hiding 13.4M comma-separated timestamps).

The modeling question: at the moment a customer visits a business (t = review.date), how well can we predict a negative experience (stars <= 2) using strictly point-in-time relational history? And in Parts 2 and 3: do NLP/text features from prior reviews actually beat a strong LightGBM baseline, and how do they hold up in 2020-2021 and in an unseen city?

Before training a single model, turning 5 raw tables into 1 row per review for Philadelphia (967,871 reviews) and our Tampa holdout (455,463 reviews) surfaced 4 findings worth sharing:

1. Static snapshot tables quietly leak years of future outcomes.
Yelp's business.json and user.json store end-of-dataset (~2022) averages and counts. On a 2015 Philadelphia review, joining static business.stars leaks a median of 119 future reviews (still 32 in 2019), diverges from true point-in-time rating by 0.23 stars MAE, and inflates |corr| with negative reviews from 0.405 to 0.442 in 2019. We drop every snapshot field at read time and reconstruct all counts, rolling 90-day windows, tips, check-ins, and prior text strictly with ts < t_anchor in Polars (verified by bitwise future-perturbation tests in CI).

2. Base rates drift across both time and city.
Philadelphia review volume cut in half in 2020 (101K in 2019 to 50K in 2020) while negative-review rates climbed from 20.6% (2015-17 train) to 21.6% (2019) to 23.8% (2021). Tampa 2019 starts even higher at 24.8% (+3.2 pp above Philly the same year).

3. Cold start is wildly asymmetric: it is users, not businesses.
With a pre-2015 warm-up window, under 1% of study reviews hit a zero-history business, so 99.4% of rows have prior business text. Meanwhile, 32% of Philly reviews (37% in Tampa) come from first-time in-metro users, and they are nearly 2x as negative on established businesses (29.6% vs. 16.7% for repeat users).

4. Missingness is informative, not random.
Negative rates fall monotonically from $ (22.1%) to $$$$ (13.6%), yet rows with missing price_range jump to 29.0% negative (35.8% in Tampa). Why? Automotive (39.5%), Home Services (32.5%), and Health & Medical (30.7%) rarely carry restaurant price tags and generate roughly double the complaint rate of Restaurants (18.7%).

Swipe through the 2-slide summary for the 5-table point-in-time merge map and real-data EDA charts.

Part 2 next: 4 ways to put prior customer text into LightGBM (from zero-NLP text stats to TF-IDF stacking, SVD, and local MiniLM embeddings).

#DataScience #MachineLearning #AppliedML #Polars #FeatureEngineering
