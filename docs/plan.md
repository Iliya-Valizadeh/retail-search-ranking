# Plan for the neural search models

Written on December 24, 2026, before any training run. Only a test of the code on 12 queries came first. The git history shows the date.

## Question

Can a small transformer trained on real shopping queries beat the LightGBM ranker, and is it fast enough to run in someone's browser?

## Queries

| Group | Queries | Use |
|---|---|---|
| Fit | 18,879 | The models learn from these |
| Practice | 2,000 | Every choice is made here |
| Seen test | 4,000 | Already scored by the first version of this repo, so not used |
| Closed test | 4,956 | Scored once, at the end |

Nine training queries were dropped because a test query has the same words. `training/splits.csv` holds the role of every query, and `training/common.py` only loads a role that is asked for by name.

## Practice rounds

1. A small model (MiniLM, 6 layers). Which loss is better, and does the bullet text help?
2. Two bigger models with the winner of round 1. The better one becomes the teacher.
3. The small model again, now also copying the teacher. Next to it, a retriever that finds candidates.
4. A search over every US product in the data, about 1.2 million, instead of a short list.
5. The student in smaller sizes: 6, 4 and 2 layers, and a tiny one. A search has to feel instant on an ordinary laptop, and the first test page took 2 seconds with 6 layers.

6. The chosen size again from two more random starts, to see how much luck is in the number. The first one ships whatever these say.

The first run of round 1 and round 4 ran out of memory on three jobs: both long text models and the full store search. They run again in `training/practice_full.py` with smaller pieces and nothing else changed. Until then the short text is only a default, not a winner.

Each choice goes to the higher NDCG@10 on the practice queries. **Size is the exception.** The shipped student is the smallest one that stays within 0.005 of the 6 layer one. This rule was written before any of the sizes were trained.

## One change, written before the closed test was opened

The longer text won round 1. With the bullet points the small model scores 0.7728, and with the title and brand alone it scores 0.7639. By the rule above the longer text should ship.

It doesn't, because of speed. The bullet points give the model about 160 pieces of words to read for each product instead of 35, and the page was already too slow. Training also took 50 minutes instead of 14. So the shipped model and its teacher read the title and brand only. The 0.009 is the price of that choice, and a shop with its own servers could take it back.

The sizes gave a clear answer. Six layers scored 0.7720, four scored 0.7660 and two scored 0.7339, so by the 0.005 rule six layers ship. The other two random starts scored 0.7722 and 0.7725.

LightGBM gets a fair chance too. It learns from the same 18,879 queries, and its settings are picked on the practice queries.

## The final test

Scored once on the closed queries, with the exact small files that the demo ships:

- Keyword match, ready made embeddings, and the LightGBM ranker trained on all fit queries
- The teacher, the small student, and the student after it is shrunk for the browser

**Main question:** the shrunk student minus LightGBM, per query, with a 95% interval from resampling queries. It counts as better only if the whole interval is above zero. The result is published either way.

**Speed:** the middle and the slowest 5% of answer times, measured on a normal processor with no GPU.

## Known limits before starting

- The data is Amazon's from 2022. It is not Home Depot's.
- People judged about 20 products per query, so the full store search can't give credit for good products nobody judged.
- About a quarter of the test pairs use a product that also appears under a different training query. That is how the benchmark was made.
