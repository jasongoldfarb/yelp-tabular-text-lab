I trained a model on Philadelphia, then scored COVID-era reviews with zero retraining. The ranking held. The calibration error nearly doubled.

This is Part 3 of my Yelp negative-review lab. Same Philadelphia 2015-2017 models, two real shifts:
- Philadelphia 2020-2021 (COVID, 103K reviews)
- Tampa 2019 (an unseen city, 64K reviews, every business new to the model)

Three takeaways:

1. Ranking traveled. Calibration didn't.
The no-text LightGBM held its AUC from Philly 2019 (0.818) to Tampa (0.819) and rose to 0.831 under COVID. But as COVID pushed the negative rate up 1.7 points, calibration error went from 0.0068 to 0.0132. Good ranking can hide drifted probabilities.

2. Embeddings earned their keep under shift.
In Philly 2019, TF-IDF and MiniLM tied. Under COVID, MiniLM pulled significantly ahead of both the no-text model and TF-IDF. In Tampa, TF-IDF's gain faded into noise, while MiniLM stayed significant and cut calibration error nearly in half.

3. Triage held everywhere.
Flagging the riskiest 10% of reviews hit 70% to 76% precision across all three tests, about 3x the base rate. The no-text model alone came within a point of that each time. The hard edge was brand-new businesses reviewed by first-time reviewers, where AUC dropped to 0.67-0.74.

So which model would I choose?
- To explain what drives negative reviews: the no-text LightGBM. 8 seconds to train, and drivers anyone can read.
- To score across time and new cities: add MiniLM. It was the only text method that stayed significant in all three tests.
- For TF-IDF across cities: test it per city. It faded in Tampa but held up in a follow-up check on Tucson.

What I'd test next: recalibrating the no-text model before reaching for more data.

Want to test your own city? The repo supports any Yelp metro. Swipe the 2-slide summary. Repo and all 3 notebooks are in the comments.

When your models face drift, do you recalibrate first, retrain, or swap representations?

#DataScience #MachineLearning #AppliedML #NLP #MLOps
