# What is weak

Ranked by how much each one could change the result.

1. The data is Amazon's from 2022. A hardware store's shoppers use other words and its shelves hold other products. The method carries over and the numbers may not.
2. A better score isn't a sale. The score says how well the order agrees with people who judged the products. Nobody has shopped with this ranking. [The test on real shoppers](online_test.md) is written and hasn't been run.
3. People judged about 20 products per search. When the engine searches the whole store, a good product nobody judged counts as a miss. Those numbers compare ways of searching. They don't say what share of results is good.
4. The page searches a small store. It holds products picked by 211 home improvement searches I wrote. Other searches will find little.
5. About a quarter of the test pairs use a product that also appears under a different training search. The benchmark was made that way. The score on searches where every product is new is in `reports/neural.json`.
6. The rival had less tuning. LightGBM got four settings on the same training searches. The transformers got more attention.
7. One model ships. Two more random starts show how much luck is in the number, and the first start ships whatever they say.
8. The page picks 50 products and reads only those. If neither the words nor the meaning finds a product, the second model never sees it.
9. English only. The training searches come from the US store.
