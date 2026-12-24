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
| LightGBM NDCG@10 and 95% interval | 0.721 (0.712 to 0.730) | `reports/metrics.json#models.lgbm` |
| Paired gap LightGBM minus BM25 and 95% interval | 0.028 (0.021 to 0.036) | `reports/metrics.json#gap_lgbm_minus_bm25` |
| Paired gap LightGBM minus embeddings and 95% interval | 0.014 (0.009 to 0.020) | `reports/metrics.json#gap_lgbm_minus_embed` |
| Feature gain, embeddings and BM25 | 16,073 and 4,879 | `reports/metrics.json#feature_gain` |
| Worst queries listed, before and after the fix | 12 | `reports/failures_before_fix.md`, `reports/failures.md` |
| Failure groups by hand: negation 4, typo or rare brand 3, accessory 2, part number 1, other 2 | 4, 3, 2, 1, 2 | hand sort of `reports/failures_before_fix.md` |
| Bootstrap resamples | 1,000 | `src/rank.py` |
| Gains E, S, C, I | 1.0, 0.1, 0.01, 0 | `src/rank.py#GAIN` |
| Products per query, about | 20 | 39,930 pairs over 2,000 queries |
| Run times, main and fresh check | 24 and 10 minutes | `time`, real 24m24s and 10m14s on a Ryzen 3 7320U |
| Fresh queries, none in the first sample | 2,000 | `reports/fresh_check.json#n_fresh_queries` |
| Fresh negation queries, before, after, change and interval | 155, 0.566, 0.609, +0.043 (0.022 to 0.066) | `reports/fresh_check.json#negation` |
| All fresh queries, before, after, change and interval | 0.722, 0.724, +0.002 (-0.002 to 0.005) | `reports/fresh_check.json#all` |
| First sample negation queries and change | 164, +0.047 | `reports/metrics.json#negation_fix` |
| Simple text features | 6 | `src/rank.py#FEATURES` |
