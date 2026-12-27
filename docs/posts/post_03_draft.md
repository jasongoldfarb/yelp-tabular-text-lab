In Part 2, simple TF-IDF tied local MiniLM embeddings on Philadelphia 2019 for 8x less compute.

So the real question for Part 3: what happens when you ship those exact Philadelphia 2015-2017 models with ZERO retraining into two real-world stress tests?
- Philadelphia 2020-2021 (COVID behavioral shift, 103K reviews)
- Tampa 2019 (an unseen city, 100% unseen businesses, 64K reviews)

Three takeaways from 5,000 paired and business-clustered bootstrap draws per holdout:

1. Ranking traveled surprisingly well, while calibration drifted under COVID.
Tabular LightGBM (M1) held steady from Philly 2019 (0.8183 ROC-AUC) to Tampa 2019 (0.8185) and actually rose to 0.8313 during COVID. But as COVID shifted the negative rate up +1.7 pp, M1's calibration error (ECE) nearly doubled (0.0068 to 0.0132). Good ranking can mask drifted probabilities if you stop watching calibration.

2. Regime shift is where MiniLM embeddings finally earned their keep.
In Philly 2019, TF-IDF and MiniLM tied (p=0.96). Under COVID, MiniLM (M3) pulled significantly ahead of both tabular M1 (+0.0032 PR-AUC, clustered p<0.0001) and TF-IDF (+0.0018 PR-AUC, p=0.008). In Tampa, where Philly-specific TF-IDF tokens disappear, TF-IDF lost clustered significance vs. M1 (p=0.092), while MiniLM stayed significant on PR-AUC (p=0.047) and Brier (p=0.008), cutting calibration error nearly in half (0.0050 vs. 0.0092). Meanwhile naive text (stats or blind SVD) lagged in all 3 holdouts.

3. Practical triage held up across every regime, and double cold-start is the hard edge.
Flagging just the riskiest 10% of incoming reviews hit 70.3% (Philly 2019), 76.2% (COVID), and 76.0% (Tampa) precision, catching ~1 in 3 negative reviews without arbitrary cost cutoffs. Repeat customers ranked cleanly (0.82-0.84 AUC), while brand-new businesses reviewed by first-time users dropped to 0.67-0.74 AUC.

The full 3-part rule of thumb: nail your tabular baseline first, use GroupKFold OOF stacking (never blind SVD) if you add text, and reach for embeddings when regime shifts, cross-domain transfer, or tight calibration matter.

Want to test your own city? The repo supports any Yelp metro via --holdout-metro (Nashville, New Orleans, Tucson, and more). Swipe the 2-slide summary; repo and all 3 reproducible notebooks are in the comments.

When your models face drift, do you recalibrate first, retrain, or swap representations?

#DataScience #MachineLearning #AppliedML #NLP #MLOps
