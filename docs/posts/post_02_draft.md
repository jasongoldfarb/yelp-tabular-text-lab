Everyone asks whether adding NLP or embeddings beats a strong tabular LightGBM model.

In Part 2 of my Yelp tabular + text lab (Philadelphia 2015-2017 train, 2018 val, 2019 test, 101K test rows), I tested 4 ways to feed strictly prior customer reviews into LightGBM, from zero-NLP stats to local all-MiniLM-L6-v2 embeddings.

The honest answer: it depends on how you add the text, how strong your tabular baseline already is, and whether the lift earns the compute.

Three things stood out from the real results (verified with 5,000 row-paired and business-clustered bootstrap draws):

1. Strong tabular history is hard to beat, and naive text actually hurt.
Moving from Logistic Regression to LightGBM on prior tabular history alone jumped +0.0168 ROC-AUC (0.8014 to 0.8183) in 8 seconds. Tacking on zero-NLP text stats (M1+) or blind 30-dim TF-IDF + SVD via skrub (M2b) both significantly dipped below tabular LightGBM on ROC-AUC and worsened calibration.

2. Proper OOF stacking works, but look at the lift-to-compute ratio.
Using 5-fold GroupKFold by business_id to avoid leakage, TF-IDF (M2a, ~11 min) delivered +0.0021 PR-AUC over tabular LightGBM. Local MiniLM embeddings (M3, ~87 min on Apple Silicon GPU) delivered +0.0024 PR-AUC, best calibration (ECE 0.0064), and Top-10% precision of 70.3% (catching nearly 1 in 3 negative reviews without picking an arbitrary cost threshold). Yet head-to-head on ROC-AUC, TF-IDF and MiniLM statistically tied (p=0.96) for 8x less compute, while combining both (M3+) reached +0.0033 PR-AUC. Even when LightGBM gave MiniLM 11.4% of split gain, prior text overlaps heavily with historical star ratings.

3. Inspect what your text model actually learned (and real data always bites).
Vectorizing each unique review once and pooling with a sparse matrix cut M2a's feature build from a 9+ min stall to 70s (and caught 13 duplicate raw tip rows along the way). Better yet, inspecting TF-IDF weights exposed Philly-specific terms like "ppa" (Philadelphia Parking Authority), "amish", and "rocky" (plus local restaurant and chain names, filtered from the chart) right beside universal complaints like "worst", "scam", and "dirty", because min_df=20 counts reviews, not distinct businesses.

Swipe the 2-slide summary for the benchmark ladder, bootstrap CIs, and top learned n-grams. Repo and reproducible notebook are in the comments.

Part 3 next: zero-retrain stress testing on COVID 2020-2021 and Tampa 2019, where those Philly tokens vanish.

When have you seen simple TF-IDF hold its own against embeddings in production?

#DataScience #MachineLearning #NLP #LightGBM #AppliedML
