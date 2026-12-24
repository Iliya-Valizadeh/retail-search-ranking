# What was weak in the first version

Ranked by how much each could change the result.

1. It reranks a short list, it does not search a catalogue. Each query comes with about 20 judged products. A real search system first has to find those 20 among millions. This repo covers only the second step.
2. The data is Amazon's, not a hardware store's. Queries for tools and building supplies may behave differently. The method carries over, the numbers may not.
3. One sample of 2,000 test queries and one seed. The intervals cover query sampling. They do not cover a different training sample or different LightGBM settings, which I did not tune.
4. Embeddings use titles only. Descriptions and bullet points were left out to keep the run under half an hour on a laptop.
5. The gap over embeddings alone is small, 0.014 NDCG@10, and it comes from one train and test split. Its paired interval (0.009 to 0.020) excludes zero, but I did not repeat the split.
6. The negation rule is crude. It flags the one or two words after "not", "without" or "no", so "no slip mat" would wrongly treat "slip" as excluded. It still helped on fresh queries, but a real system would parse the query properly.
