"""Search the whole store, not a short list: every US product in the data, about 1.2 million.

For each query, how many of its known Exact products are in the first 100 results?
Three ways to search are compared: keywords (BM25), the ready made embeddings, and the
retriever trained here. A mix of keywords and vectors is scored too.

People only judged about 20 products per query, so a good product nobody judged counts
as nothing. The numbers compare methods. They are not the share of good results.

Run: python training/catalogue.py --role practice --retriever retriever
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModel, AutoTokenizer

from common import DATA, DEVICE, OUT, load, product_text, rank
from train_retriever import BASE, embed_all

DEPTH = 100


def recall(found: np.ndarray, wanted: list[set[int]], k: int) -> np.ndarray:
    return np.array([len(w.intersection(f[:k])) / min(len(w), k) for f, w in zip(found.tolist(), wanted)])


def mix(lists: list[np.ndarray], depth: int = DEPTH, k: int = 60) -> np.ndarray:
    """Reciprocal rank fusion: a product gets 1 / (60 + place) from every list it is in."""
    out = []
    for rows in zip(*[x.tolist() for x in lists]):
        points: dict[int, float] = {}
        for row in rows:
            for place, item in enumerate(row):
                points[item] = points.get(item, 0.0) + 1.0 / (k + place + 1)
        out.append(sorted(points, key=lambda i: (-points[i], i))[:depth])
    return np.array(out)


@torch.no_grad()
def vector_search(path: str, texts: list[str], queries: list[str]) -> tuple[np.ndarray, float]:
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path).float().to(DEVICE)
    start = time.time()
    items = embed_all(model, tok, texts, park=True)
    minutes = (time.time() - start) / 60
    q = embed_all(model, tok, queries).half()
    del model
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    else:
        items, q = items.float(), q.float()  # a normal processor has no fast half precision
    items = items.to(DEVICE)
    top = [torch.topk(q[i : i + 64] @ items.T, DEPTH, dim=1).indices.cpu() for i in range(0, len(q), 64)]
    return torch.cat(top).numpy(), minutes


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--role", default="practice")
    a.add_argument("--retriever", default="retriever")
    a.add_argument("--limit-products", type=int, default=0)
    args = a.parse_args()
    import bm25s

    cols = ["product_id", "product_title", "product_brand"]
    prod = pq.read_table(
        DATA / "esci_products.parquet", columns=cols, filters=[("product_locale", "==", "us")]
    ).to_pandas()
    if args.limit_products:
        prod = prod.head(args.limit_products)
    texts = product_text(prod, "short").tolist()
    row = dict(zip(prod.product_id, range(len(prod))))
    df = load([args.role])
    exact = df[(df.esci_label == "E") & df.product_id.isin(row)]
    wanted = exact.groupby("query_id").product_id.apply(lambda s: {row[i] for i in s})
    queries = exact.groupby("query_id")["query"].first().loc[wanted.index].tolist()
    wanted_list = wanted.tolist()

    engine = bm25s.BM25()
    engine.index(
        bm25s.tokenize([" ".join(rank.tokens(t)) for t in texts], stopwords=None, show_progress=False),
        show_progress=False,
    )
    found = {
        "keywords": engine.retrieve(
            bm25s.tokenize([" ".join(rank.tokens(q)) for q in queries], stopwords=None, show_progress=False),
            k=DEPTH,
            show_progress=False,
        )[0]
    }
    res = {"role": args.role, "products": len(prod), "queries": len(queries), "recall": {}}
    found["ready_made"], _ = vector_search(BASE, texts, queries)
    found["trained"], res["embed_minutes"] = vector_search(str(OUT / args.retriever), texts, queries)
    found["keywords_and_trained"] = mix([found["keywords"], found["trained"]])
    per = {k: recall(v, wanted_list, DEPTH) for k, v in found.items()}
    for name, v in per.items():
        lo, hi = rank.bootstrap(v)
        res["recall"][name] = {
            "at_100": round(float(v.mean()), 4),
            "ci_low": round(lo, 4),
            "ci_high": round(hi, 4),
            "at_10": round(float(recall(found[name], wanted_list, 10).mean()), 4),
        }
    for name in ("ready_made", "keywords"):
        d = per["trained"] - per[name]
        lo, hi = rank.bootstrap(d)
        res[f"trained_minus_{name}"] = {
            "gap": round(float(d.mean()), 4),
            "ci_low": round(lo, 4),
            "ci_high": round(hi, 4),
        }
    print(json.dumps(res, indent=1), flush=True)
    (OUT / f"catalogue_{args.role}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
