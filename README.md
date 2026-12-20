# Product search ranking

When someone types "cordless drill 20v" into a store's search box, the store has to decide which products go first. This repo ranks products for real shopping queries and measures how good the order is.

The data is Amazon's public [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (Apache 2.0). It is not Home Depot data. Each query comes with about 20 products that people labelled Exact, Substitute, Complement or Irrelevant.

## Result

Scored on 2,000 held-out queries (39,930 query and product pairs) with NDCG@10. 1.0 means every query had its best products on top.

| Ranker | NDCG@10 | 95% interval |
|---|---|---|
| Random order | 0.583 | 0.573 to 0.592 |
| Keyword match (BM25) | 0.693 | 0.684 to 0.702 |
| Sentence embeddings (MiniLM) | 0.707 | 0.698 to 0.716 |
| LightGBM ranker on all signals | 0.717 | 0.709 to 0.727 |

The LightGBM ranker beats keyword match by 0.025 per query, and the paired interval (0.018 to 0.032) stays above zero. Its edge over embeddings alone is smaller, and those two intervals overlap, so I do not claim it beats embeddings. Random order already scores 0.583 because most judged products are relevant to the query.

## Where it fails

[reports/failures.md](reports/failures.md) lists the 12 queries ranked worst. I sorted them by hand:

| Pattern | Queries | Example | Fix a search team would try |
|---|---|---|---|
| Negation | 4 | "laptop not chromebook" | Treat "not" and "without" as filters, not words to match |
| Typo or rare brand name | 3 | "swixx butter knife" | Spelling correction before ranking |
| Accessory for another product | 2 | "cotton liners for crocs" | Learn which word is the product and which is the target |
| Part number | 1 | "jms580" | Exact lookup on model and SKU fields |
| Other | 2 | "john winters" | None clear |

Negation is the largest group. Keyword overlap and embeddings both reward "chromebook" for appearing, even when the shopper asked to exclude it.

## How it works

1. `src/rank.py` loads the English small version of the dataset and samples 3,000 training and 2,000 test queries with a fixed seed.
2. It scores every pair with BM25 on the title, cosine similarity of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeddings run on my laptop, and five simple text features (word overlap, query coverage, title length, brand in query, matching numbers).
3. LightGBM with the LambdaRank objective learns to order products from those features on the training queries.
4. NDCG@10 uses the gains from the dataset paper (Exact 1.0, Substitute 0.1, Complement 0.01, Irrelevant 0). Intervals come from 1,000 bootstrap resamples of queries.

The embedding similarity carries the most weight in the ranker (gain 16,053), about three times keyword match (5,156).

## Run it

```
sh scripts/get_data.sh
pip install -r requirements.txt
python src/rank.py
pytest -q tests
```

The full run took 21 minutes on a laptop CPU, mostly embedding titles. Every number above is in [reports/metrics.json](reports/metrics.json) and traced in [CLAIMS.md](CLAIMS.md). Limits are in [docs/whats_weak.md](docs/whats_weak.md).
