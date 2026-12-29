An 8-second LightGBM model with no text hit 0.818 AUC. 87 minutes of embeddings barely moved it.

This is Part 2 of my Yelp negative-review lab: trained on Philadelphia 2015-2017, tested on 101K reviews from 2019.

I tried 4 ways to feed prior customer reviews into the model: simple text stats, TF-IDF + SVD, out-of-fold TF-IDF, and local MiniLM embeddings.

Three takeaways:

1. The no-text model did the heavy lifting.
Prior star ratings, business attributes and check-in history alone reached 69.9% precision on the riskiest 10% of reviews, 3.2x the base rate. The two quick text add-ons (text stats and TF-IDF + SVD) scored slightly below it.

2. Careful text helped, but only a little.
Out-of-fold TF-IDF (11 minutes) and MiniLM embeddings (87 minutes) both beat the baseline by a statistically real margin. In practice, that moved top-10% precision from 69.9% to 70.3%. The two tied on ranking, so TF-IDF got there for 8x less compute.

3. Look at what your text model learned.
The top TF-IDF terms included "worst", "scam" and "dirty", right beside "ppa" (the Philadelphia Parking Authority), "amish" and "rocky". Part of the model was learning Philadelphia, not complaints.

My read: prior text carries real signal, but historical star ratings already capture most of it. Check how strong your tabular baseline is before paying for embeddings.

Swipe the 2-slide summary for the full model ladder, the bootstrap intervals (5,000 business-clustered draws) and the top learned terms. Repo and notebook are in the comments.

Part 3 next: the same models, zero retraining, on COVID-era reviews and a new city.

When have you seen simple TF-IDF hold its own against embeddings in production?

#DataScience #MachineLearning #NLP #LightGBM #AppliedML
