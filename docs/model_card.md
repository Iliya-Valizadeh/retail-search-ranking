# Model card: product search models

## What they do

- The retriever turns a search and a product title into lists of numbers, so products with a similar meaning can be found quickly.
- The reranker reads the search and one product title together and says how well they fit.

Both are small transformers (MiniLM). The reranker learned from a bigger model (DeBERTa).

## Made for

Showing how product search works, on a page anyone can open. They aren't meant to run a store as they are.

## Data

- [Amazon's Shopping Queries data](https://github.com/amazon-science/esci-data), US part, Apache 2.0 licence
- 18,879 searches to learn from, 2,000 to make choices and 4,956 kept closed until the end
- Only the product title and brand are read. No shopper, price or click data

## How they're watched

The service keeps the number of words, the top score and the time of each search, and never the words. It raises an alarm when the searches stop looking like the ones it was tested on. `reports/neural.json` holds a test of that alarm.

## When not to use them

- To judge a product's safety or quality. They only compare words.
- For searches in other languages.
- To decide anything about a person.

Results are in the [README](../README.md) and the limits in [whats_weak.md](whats_weak.md).
