Joining Yelp's business table onto a 2015 review quietly leaks a median of 119 future reviews.

That was the first lesson from a side lab I built to get real reps with two things: Polars for multi-table local ETL, and practical ways to bring text into a tabular model.

The setup: Yelp's Open Dataset. 5 raw JSON tables, 8.65 GB, nearly 7M reviews. The question: what drives a negative review (1-2 stars)?

I trained on Philadelphia 2015-2017 and held out three tests:
- Philadelphia 2019 (a normal year)
- Philadelphia 2020-2021 (COVID)
- Tampa 2019 (a city the model never saw)

Three things I learned before training a single model:

1. Leakage hides in snapshot tables.
Yelp's business and user tables are ~2022 snapshots. Use them as features and your 2015 rows can see the future. I rebuilt every history from prior events only, using Polars as-of joins, in about 3.5 minutes on a laptop.

2. The baseline moves with time and place.
Philadelphia's negative rate climbed to 23.8% by 2021. Tampa 2019 started at 24.8%, 3.2 points above Philly the same year.

3. Cold start is a reviewer problem, not a business problem.
Under 1% of reviews hit a business with no history. But 32% come from first-time reviewers, and they are nearly 2x as negative as repeat reviewers (29.6% vs. 16.7%). A bad experience is often what prompts a first review.

Swipe the 2-slide summary for the merge map and charts. Repo and notebook are in the comments.

Part 2 next: 4 ways to put customer text into LightGBM, and whether any of them earned the compute.

If you've moved heavy local ETL from pandas to Polars: what surprised you most?

#DataScience #MachineLearning #Polars #AppliedML #FeatureEngineering
