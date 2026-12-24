# Search that puts the right product on top

**I trained a small transformer on 18,879 real shopping searches. It orders products better than the usual keyword match, and it's small enough to run inside your browser.** It was tested once, on 4,956 searches that stayed closed until the end.

**[Try it in your browser](https://iliya-valizadeh.github.io/retail-search-ranking/?q=drill%20without%20battery)**

[![Two result lists for the search "drill without battery". My model puts drills sold without a battery on top. Keyword match puts a chainsaw and a leaf blower on top.](docs/images/drill_without_battery.png)](https://iliya-valizadeh.github.io/retail-search-ranking/?q=drill%20without%20battery)

| How products are ordered | Score | 95% range |
|---|---|---|
| Random | 0.577 | 0.572 to 0.584 |
| Keyword match (BM25) | 0.694 | 0.689 to 0.700 |
| Ready made embeddings | 0.710 | 0.704 to 0.715 |
| LightGBM on all signals | 0.729 | 0.724 to 0.735 |
| **My small transformer, the one you can try** | **0.775** | 0.769 to 0.780 |
| The big one that taught it | 0.801 | 0.796 to 0.806 |

The score is NDCG@10, and 1.0 means every search had its best products first. Each method puts the same 20 or so products in order for every search, the ones people had already judged. That's why even random order gets 0.577. Searching the whole store is a harder test and it comes further down.

## In plain words

Type "drill without battery" into a store's search box and keyword match gives you a chainsaw, because the chainsaw's name says "without battery". The store needs something that reads the whole search and knows you want a drill.

I taught a model that with a public set of searches where people had marked which products fit. A big model learned first and then taught a small one. On searches it had never seen, the small one scored 0.775. The best older method scored 0.729.

The biggest gain is on searches that say "not" or "without". On 412 of those it scored 0.713 and the best older method scored 0.644. It also holds up on products it had never seen, with 0.784 against 0.744 on 899 searches.

The data is [Amazon's](https://github.com/amazon-science/esci-data), from 2022. It isn't Home Depot's.

## What happens when you search

```mermaid
flowchart LR
    A[Your words] --> B[Keyword match]
    A --> C[Meaning match<br>small transformer I trained]
    B --> D[Best 32 of both]
    C --> D
    D --> E[Second transformer reads each<br>search and product together]
    E --> F[Top 10]
```

The page holds 44,537 home improvement products. I also searched every US product in the data, about 1.2 million. There my trained search found 52% of the good products in its first 100 results and keyword match found 44%. With both together it was 55%.

## Three choices that mattered

1. **How small can it be?** I wrote the rule first: ship the smallest model that stays within 0.005 of the 6 layer one. Six layers scored 0.772 on practice searches, four scored 0.766 and two scored 0.734. So six ship.
2. **Does more text help?** Yes, a little. The score went from 0.764 to 0.773 when the model also read the bullet points. It would have to read more than four times as much for every product, so I left them out to keep the page fast.
3. **A teacher helps.** In the first short training the small model scored 0.764 alone and 0.769 with the teacher's help. Training it twice as long with the teacher gave the 0.772 above.

## For data scientists

| Part | What it is |
|---|---|
| First model | Bi-encoder, fine-tuned from all-MiniLM-L6-v2, 23 MB |
| Second model | Cross-encoder with 6 layers, fine-tuned from ms-marco-MiniLM-L6-v2, 23 MB |
| Teacher | DeBERTa v3 base, fine-tuned on the same searches |
| In the browser | 8-bit ONNX files. Shrinking them changed the practice score by less than 0.001 |
| Training data | 18,879 US searches from Amazon ESCI, with 2,000 more kept for every choice |
| Score | NDCG@10 with the gains from the ESCI paper: Exact 1, Substitute 0.1, Complement 0.01, Irrelevant 0 |
| Ranges | 1,000 resamples of the searches |
| LightGBM | Keyword score, embedding score, word overlap, title length, brand, numbers and a flag for "not" and "without" |
| Small model against LightGBM | 0.046 higher per search, with a 95% range of 0.041 to 0.051 |

## It keeps checking itself

- A small web service (FastAPI, Docker) answers searches and counts how fast it is. On a Kaggle processor the middle search took 0.29 seconds and the slowest 5% took 0.38 or more. In a browser on my laptop a search takes 1 to 2 seconds.
- It raises an alarm when searches stop looking like the ones it was tested on. It keeps three numbers per search and never the words.
- The tests check that the page in your browser finds and scores the same products as the Python code.
- The live page is searched once a day by a robot. If it breaks, I hear about it.

A better score isn't a sale. [How I would test it on real shoppers](docs/online_test.md) has the plan, the size of the test and what would stop it.

## Where it fails

The worst misses are typing mistakes and product codes. "ifuser" brought oil diffusers when the shopper wanted a tea infuser, and "january vouge" missed the magazine. Searches with "not" or "without" got better but still score lower than the rest. [The worst searches are listed here](reports/worst_searches.md).

The page also shows products from 2022, and it knows nothing about price or stock.

The limits are in [docs/whats_weak.md](docs/whats_weak.md). The [plan](docs/plan.md) was saved before any training. Every number here is traced in [CLAIMS.md](CLAIMS.md).

The first version of this repo was a LightGBM ranker with a fix for searches that say "not" or "without". That study is in [docs/first_version.md](docs/first_version.md).

## Run it

```bash
sh scripts/get_assets.sh                     # the trained models, from this repo's release
pip install -r service/requirements.txt
uvicorn app:app --app-dir service            # then open localhost:8000/search?q=cordless+drill
```

Training runs on one Kaggle GPU. The scripts are in [training/](training/) and `python training/kaggle/build.py` packs them.
