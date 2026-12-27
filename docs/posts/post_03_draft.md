In Part 2 of my Yelp negative-review lab, simple TF-IDF tied local MiniLM embeddings on Philadelphia 2019 for 8x less compute.

So the real test for Part 3: what happens when I take those exact Philadelphia 2015-2017 models and score two real-world shifts with zero retraining?
- Philadelphia 2020-2021 (COVID behavioral shift, 103K reviews)
- Tampa 2019 (an unseen city, 100% unseen businesses, 64K reviews)

Three takeaways from 5,000 business-clustered bootstrap draws per holdout:

1. Ranking traveled surprisingly well, while calibration drifted under COVID.
Tabular LightGBM held steady from Philly 2019 (0.8183 ROC-AUC) to Tampa 2019 (0.8185) and even rose to 0.8313 during COVID. Yet as COVID pushed the negative review rate up +1.7 pp, calibration error nearly doubled (0.0068 to 0.0132). Good ranking can mask drifted probabilities if you stop watching calibration.

2. Real-world shifts are where embeddings finally earned their keep.
In Philly 2019, TF-IDF and MiniLM statistically tied. Under COVID, MiniLM pulled significantly ahead of both tabular LightGBM (+0.0032 PR-AUC) and TF-IDF (+0.0018 PR-AUC). In Tampa, where Philly-specific TF-IDF tokens disappear, TF-IDF's gain faded into statistical noise under business-clustered testing, while MiniLM stayed significant and cut calibration error nearly in half (0.0050 vs. 0.0092 for tabular). Meanwhile, simple text stats and compressed TF-IDF + SVD lagged in all three holdouts.

3. Top-10% triage held up everywhere, while zero history on both sides remained the hard edge.
Flagging the riskiest 10% of reviews with MiniLM hit 70.3% (Philly 2019), 76.2% (COVID), and 76.0% (Tampa) precision, about 3x the base rate in every case, catching ~1 in 3 negative reviews without arbitrary cost cutoffs. The no-text model alone hit 69.9%, 75.6%, and 76.0%, so text only moved triage meaningfully under COVID. Repeat reviewers ranked cleanly (0.82-0.84 AUC), while brand-new businesses reviewed by first-time reviewers dropped to 0.67-0.74 AUC.

So which model would I actually choose?
- To explain what drives negative reviews: the no-text LightGBM. 8 seconds to train, ~99% of the best triage precision, and drivers anyone can read.
- To score across time and new cities: add MiniLM. It was the only text method that stayed significant across all three holdouts with the tightest calibration.
- Skip TF-IDF for transfer: some data is context-specific and does not generalize. TF-IDF memorized Philadelphia and faded in Tampa.

What I'd test next: recalibrating the no-text model before reaching for more data.

Want to test your own city? The repo supports any Yelp metro (Nashville, New Orleans, Tucson, and more). Swipe the 2-slide summary; repo and all 3 reproducible notebooks are in the comments.

When your models face drift, do you recalibrate first, retrain, or swap representations?

#DataScience #MachineLearning #AppliedML #NLP #MLOps
