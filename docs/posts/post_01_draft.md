Even as an experienced data scientist, there are always tools and techniques worth getting real hands-on reps with.

I wanted to run two exploratory deep dives on something messier than a clean tutorial CSV: putting Polars to work on multi-table local ETL, and comparing practical ways to bring unstructured text into a tabular model (from simple text stats to TF-IDF and local embeddings).

I built the lab on the 5 raw JSON tables in the Yelp Open Dataset (8.65 GB, nearly 7M reviews, plus 13M+ check-in timestamps) to answer a straightforward question: what drives a negative review (1-2 stars), how much lift do different text methods add over LightGBM, and which signals hold up when behavior changes?

Instead of one random split, I trained on Philadelphia (2015-2017) and held out three stress tests:
- Philadelphia 2019 (normal baseline)
- Philadelphia 2020-2021 (the COVID shift, to test generalization across a real behavioral shock)
- Tampa 2019 (zero-retrain transfer to an unseen city)

Before training a single model, building the modeling table taught me 3 things:

1. Polars shines on messy local ETL, and strict leakage hygiene still matters in exploratory work.
Yelp's business and user tables store ~2022 snapshots. Joining static business ratings onto a 2015 review quietly leaks a median of 119 future reviews. Polars streaming scans and backward as-of joins let me rebuild all history strictly from prior events in ~3.5 minutes on a laptop, with zero RAM blowups.

2. COVID and a new city both move the baseline.
Philly review volume cut in half in 2020 while negative rates climbed to 23.8% by 2021. Tampa 2019 starts even higher at 24.8% (+3.2 pp above Philly the same year).

3. "Cold start" and missing fields are strong signals, just not where you'd expect.
Most people worry about cold start (zero prior history) on brand-new businesses, yet under 1% of reviews hit a business with no prior reviews. Instead, 32% come from first-time reviewers, who are nearly 2x as negative as repeat reviewers (29.6% vs. 16.7%, a familiar selection effect: a bad experience often motivates a first review). Missing price tiers also jump to 29% negative because Yelp's $-$$$$ tags cover everyday dining and retail, leaving higher-stakes, big-ticket services like Automotive and Home Services in the missing bucket.

Swipe the 2-slide summary for the merge map and EDA charts. Repo and reproducible notebook are in the comments.

Part 2 next: 4 ways to put prior customer text into LightGBM.

For anyone who has moved heavy local ETL from pandas to Polars: what surprised you most?

#DataScience #MachineLearning #Polars #AppliedML #FeatureEngineering
