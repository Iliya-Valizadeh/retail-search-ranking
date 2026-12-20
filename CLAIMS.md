# Claims

Every number in the README, with where it comes from. Command: `python src/rank.py`.

| Claim | Value | Source |
|---|---|---|
| Test queries | 2,000 | `reports/metrics.json#n_test_queries` |
| Test query and product pairs | 39,930 | `reports/metrics.json#n_test_pairs` |
| Training queries | 3,000 | `reports/metrics.json#n_train_queries` |
| Random order NDCG@10 and 95% interval | 0.583 (0.573 to 0.592) | `reports/metrics.json#models.random` |
| BM25 NDCG@10 and 95% interval | 0.693 (0.684 to 0.702) | `reports/metrics.json#models.bm25` |
| Embeddings NDCG@10 and 95% interval | 0.707 (0.698 to 0.716) | `reports/metrics.json#models.embed` |
| LightGBM NDCG@10 and 95% interval | 0.717 (0.709 to 0.727) | `reports/metrics.json#models.lgbm` |
| Paired gap LightGBM minus BM25 and 95% interval | 0.025 (0.018 to 0.032) | `reports/metrics.json#gap_lgbm_minus_bm25` |
| Feature gain, embeddings and BM25 | 16,053 and 5,156 | `reports/metrics.json#feature_gain` |
| Worst queries listed | 12 | `reports/failures.md` |
| Failure groups by hand: negation 4, typo or rare brand 3, accessory 2, part number 1, other 2 | 4, 3, 2, 1, 2 | hand sort of `reports/failures.md` |
| Bootstrap resamples | 1,000 | `src/rank.py` |
| Gains E, S, C, I | 1.0, 0.1, 0.01, 0 | `src/rank.py#GAIN` |
| Products per query, about | 20 | 39,930 pairs over 2,000 queries |
| Run time | 21 minutes | `time python src/rank.py`, real 20m39s on a Ryzen 3 7320U |
