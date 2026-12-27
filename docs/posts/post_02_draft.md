Most data scientists feel the pull to throw more data at a model, especially unstructured text. More data is not always better.

In Part 2 of my Yelp negative-review lab (trained on Philadelphia 2015-2017, tested on 101K reviews from 2019), I ran a controlled ladder of 4 ways to bring strictly prior customer reviews into LightGBM: simple text stats, compressed TF-IDF + SVD, out-of-fold TF-IDF, and local MiniLM embeddings.

So, to text or not to text? The honest answer: it depends on how strong your tabular baseline already is, how carefully you fuse the text, and whether the lift earns the compute.

Three takeaways (stress-tested with 5,000 business-clustered bootstrap draws so high-volume shops cannot inflate significance):

1. Strong tabular history does the heavy lifting, and quick text add-ons actually hurt.
Moving from Logistic Regression to LightGBM on prior tabular history alone jumped +0.026 PR-AUC (+0.017 ROC-AUC) in 8 seconds. Tacking on zero-NLP text stats or blind 30-dimension TF-IDF + SVD both slipped below tabular LightGBM and worsened calibration.

2. Out-of-fold stacking works, but look hard at the lift-to-compute ratio.
Training text scores out-of-fold grouped by business (so the model cannot memorize a shop's past reviews) finally cleared statistical noise. TF-IDF (~11 min) added +0.0021 PR-AUC; local MiniLM embeddings (~87 min on Apple Silicon GPU) added +0.0024 PR-AUC, delivered the sharpest calibration, and hit 70.3% precision in the riskiest 10% of reviews (catching ~1 in 3 negative reviews without picking an arbitrary cost cutoff). Yet head-to-head on ranking, TF-IDF and MiniLM statistically tied for 8x less compute, while combining both reached +0.0033 PR-AUC. Prior text carries real signal, but historical star ratings already capture most of it.

3. Inspect what your text model actually learned (and watch for messy raw data).
Vectorizing each unique review once and pooling with a sparse matrix cut TF-IDF build time from a 9+ min stall to 70 seconds, and caught 13 duplicate raw tip rows along the way. Better yet, inspecting learned TF-IDF weights exposed Philly-specific terms like "ppa" (Philadelphia Parking Authority), "amish", and "rocky" right beside universal complaints like "worst", "scam", and "dirty", because a 20-review frequency cutoff counts reviews, not distinct businesses.

Swipe the 2-slide summary for the full model ladder, bootstrap intervals, and top learned terms. Repo and reproducible notebook are in the comments.

Part 3 next: zero-retrain stress testing on COVID 2020-2021 and Tampa 2019, where those Philly tokens vanish.

When have you seen simple TF-IDF hold its own against embeddings in production?

#DataScience #MachineLearning #NLP #LightGBM #AppliedML
