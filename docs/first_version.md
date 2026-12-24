# The first version: a LightGBM ranker

When someone types "cordless drill 20v" into a store's search box, the store has to decide which products go first. This repo ranks products for real shopping queries and measures how good the order is.

The data is Amazon's public [Shopping Queries Dataset](https://github.com/amazon-science/esci-data) (Apache 2.0). It is not Home Depot data. Each query comes with about 20 products that people labelled Exact, Substitute, Complement or Irrelevant.

## Result

Scored on 2,000 held-out queries (39,930 query and product pairs) with NDCG@10. 1.0 means every query had its best products on top. This table is the main run on the first test sample. I chose the negation feature after reading failures on that sample, so the fresh-query check in [Fixing the biggest failure](#fixing-the-biggest-failure) is the clean number for it.

| Ranker | NDCG@10 | 95% interval |
|---|---|---|
| Random order | 0.583 | 0.573 to 0.592 |
| Keyword match (BM25) | 0.693 | 0.684 to 0.702 |
| Sentence embeddings (MiniLM) | 0.707 | 0.698 to 0.716 |
| LightGBM ranker on all signals | 0.721 | 0.712 to 0.730 |

The LightGBM ranker scores 0.028 higher than keyword match per query, and the paired interval (0.021 to 0.036) stays above zero. The gap over embeddings alone is smaller, 0.014 per query, with a paired interval of 0.009 to 0.020 that also stays above zero. The two separate intervals in the table overlap, but the paired one is the better test because both models score the same queries. Random order already scores 0.583 because most judged products are relevant to the query.

## Where it fails

[reports/failures_before_fix.md](../reports/failures_before_fix.md) lists the 12 queries the first ranker got most wrong. I sorted them by hand:

| Pattern | Queries | Example | Fix a search team would try |
|---|---|---|---|
| Negation | 4 | "laptop not chromebook" | Treat "not" and "without" as filters, not words to match |
| Typo or rare brand name | 3 | "swixx butter knife" | Spelling correction before ranking |
| Accessory for another product | 2 | "cotton liners for crocs" | Learn which word is the product and which is the target |
| Part number | 1 | "jms580" | Exact lookup on model and SKU fields |
| Other | 2 | "john winters" | None clear |

Negation is the largest group. Keyword overlap and embeddings both reward "chromebook" for appearing, even when the shopper asked to exclude it.

## Fixing the biggest failure

I added one feature: does the title contain a word the shopper excluded with "not", "without" or "no"? Then I retrained.

I designed that feature after reading test queries, so scoring it on those same queries would flatter it. I checked it on 2,000 fresh test queries that were never loaded before:

| Queries | Count | Before | After | Change (95% interval) |
|---|---|---|---|---|
| With "not", "without" or "no" | 155 | 0.566 | 0.609 | +0.043 (0.022 to 0.066) |
| All fresh queries | 2,000 | 0.722 | 0.724 | +0.002 (-0.002 to 0.005) |

The fix helps the queries it targets and leaves the rest alone. On the first test sample the same comparison was +0.047 on 164 negation queries. The new worst 12 are in [reports/failures.md](../reports/failures.md). "laptop not chromebook" left that list, and "office chair not cover" is still on it.

## How it works

1. `src/rank.py` loads the English small version of the dataset and samples 3,000 training and 2,000 test queries with a fixed seed.
2. It scores every pair with BM25 on the title, cosine similarity of [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeddings run on my laptop, and six simple text features (word overlap, query coverage, title length, brand in query, matching numbers, excluded word in title).
3. LightGBM with the LambdaRank objective learns to order products from those features on the training queries.
4. NDCG@10 uses the gains from the dataset paper (Exact 1.0, Substitute 0.1, Complement 0.01, Irrelevant 0). Intervals come from 1,000 bootstrap resamples of queries.

The embedding similarity carries the most weight in the ranker (gain 16,073), about three times keyword match (4,879).

## Run it

```
sh scripts/get_data.sh
pip install -r requirements.txt
python src/rank.py
python src/fresh_check.py
pytest -q tests
```

The main run took 24 minutes on a laptop CPU, mostly embedding titles, and the fresh check 10 more. Every number above is in [reports/metrics.json](../reports/metrics.json) and traced in [CLAIMS.md](../CLAIMS.md). Limits are in [docs/whats_weak.md](first_version_limits.md).
