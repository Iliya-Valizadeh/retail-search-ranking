# Claims

Every number in the README, with where it comes from. The numbers of the first version are in [docs/first_version_claims.md](docs/first_version_claims.md).

| Claim | Value | Source |
|---|---|---|
| Searches to learn from, to make choices, closed test | 18,879, 2,000 and 4,956 | `training/splits.csv`, `reports/neural.json#final.queries` |
| Search and product pairs in the closed test | 100,651 | `reports/neural.json#final.pairs` |
| Random order, NDCG@10 and 95% interval | 0.577 (0.572 to 0.584) | `reports/neural.json#final.table[random]` |
| Keyword match (BM25), NDCG@10 and 95% interval | 0.694 (0.689 to 0.700) | `reports/neural.json#final.table[bm25]` |
| Ready made embeddings, NDCG@10 and 95% interval | 0.710 (0.704 to 0.715) | `reports/neural.json#final.table[embed]` |
| LightGBM on all signals, NDCG@10 and 95% interval | 0.729 (0.724 to 0.735) | `reports/neural.json#final.table[lgbm]` |
| Small transformer, as shipped, NDCG@10 and 95% interval | 0.775 (0.769 to 0.780) | `reports/neural.json#final.table[shipped]` |
| Small transformer, full size file, NDCG@10 and 95% interval | 0.775 (0.769 to 0.780) | `reports/neural.json#final.table[student]` |
| Big transformer (the teacher), NDCG@10 and 95% interval | 0.801 (0.796 to 0.806) | `reports/neural.json#final.table[teacher]` |
| Shipped minus lightgbm, paired gap and 95% interval | 0.046 (0.041 to 0.051) | `reports/neural.json#final.gaps.shipped_minus_lightgbm` |
| Shipped minus keywords, paired gap and 95% interval | 0.081 (0.075 to 0.087) | `reports/neural.json#final.gaps.shipped_minus_keywords` |
| Shipped minus ready made, paired gap and 95% interval | 0.065 (0.060 to 0.071) | `reports/neural.json#final.gaps.shipped_minus_ready_made` |
| Teacher minus shipped, paired gap and 95% interval | 0.026 (0.022 to 0.030) | `reports/neural.json#final.gaps.teacher_minus_shipped` |
| Shipped minus student, paired gap and 95% interval | 0.000 (-0.001 to 0.001) | `reports/neural.json#final.gaps.shipped_minus_student` |
| All products new, searches, shipped and LightGBM | 899, 0.784 and 0.744, gap 0.040 (0.027 to 0.051) | `reports/neural.json#final.parts.all_products_new` |
| Says not or without, searches, shipped and LightGBM | 412, 0.713 and 0.644, gap 0.068 (0.051 to 0.086) | `reports/neural.json#final.parts.says_not_or_without` |
| Whole store of 1,215,854 products, share of good products in the first 100, keywords | 44% (43.1% to 45.2%) | `reports/neural.json#whole_store.recall.keywords` |
| Whole store of 1,215,854 products, share of good products in the first 100, ready made | 44% (43.1% to 45.1%) | `reports/neural.json#whole_store.recall.ready_made` |
| Whole store of 1,215,854 products, share of good products in the first 100, trained | 52% (51.0% to 53.0%) | `reports/neural.json#whole_store.recall.trained` |
| Whole store of 1,215,854 products, share of good products in the first 100, keywords and trained | 55% (53.5% to 55.5%) | `reports/neural.json#whole_store.recall.keywords_and_trained` |
| Practice score by size: 6 layers, 4 layers, 2 layers, tiny | 0.772, 0.766, 0.734, 0.727 | `reports/neural.json#sizes` |
| The 6 layer model from two more random starts | 0.772 and 0.772 | `reports/neural.json#sizes` |
| Practice score without and with the bullet points | 0.764 and 0.773 | `reports/neural.json#practice_full` |
| How much more the model would read with bullet points | 161 pieces of words per product instead of 36 | first 5,000 US products, after the length limits in `training/practice.py` |
| Practice score alone and with a teacher | 0.764 and 0.769 | `reports/neural.json#practice.runs` |
| Rule for the size | smallest within 0.005 | `docs/plan.md` |
| Every US product in the data, about 1.2 million | 1,215,854 | `reports/neural.json#whole_store.products` |
| Best possible score | 1.0 | how NDCG is defined, `src/rank.py` |
| Products on the page | 44,537 | `out/finish2` run, `assets/products.json` |
| Middle search and slowest 5%, 300 normal searches, one Kaggle processor | 0.29 and 0.38 seconds | `reports/neural.json#watch.normal` |
| Search in a browser on my laptop | 1 to 2 seconds | seven searches timed on the page, Dec 24, 2026 |
| Alarm on normal searches, other departments and Spanish searches | quiet, raised, raised | `reports/neural.json#watch` |
| Shrunk file against the full size file, practice searches | 0.772 and 0.772 | `reports/neural.json#shrink` |
| Size of each model file | 23 MB and 23 MB | `reports/neural.json#shrink.megabytes` |
| Practice score change from shrinking | less than 0.001 | `reports/neural.json#shrink.shrunk_minus_full`, 0.0003 (−0.0015 to 0.0022) |
| Gains for Exact, Substitute, Complement, Irrelevant | 1, 0.1, 0.01, 0 | `src/rank.py`, from the ESCI paper |
| Judged products per search in the closed test | about 20 | 100,651 pairs over 4,956 searches |
| Score against keyword match, used on the resume | 12% higher | 0.7751 divided by 0.6943 is 1.116, `reports/neural.json#final.table` |
| Score against keyword match, shown on my other pages | 12% | `reports/headline.json#better_than_keywords` |
| Closed test searches, shown on my other pages | 4,956 | `reports/headline.json#closed_test_searches` |
