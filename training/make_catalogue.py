"""Pick the products the demo can search, and store their vectors.

The full data has 1.2 million products from every department. The demo keeps the ones
found by the 211 home improvement searches in home_searches.txt, through keywords and vectors,
so neither way of searching gets a head start.

Run: python training/make_catalogue.py   (writes out/products.json and out/vectors.bin)
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
import pyarrow.parquet as pq

from common import DATA, HERE, OUT, product_text
from engine import Keywords, Retriever

SKIP = re.compile(
    r"\b(?:sex|sexy|adult|vibrator|lingerie|erotic|gun|rifle|pistol|ammo|knife|trump|biden|cbd|vape|bong)\b", re.I
)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--per-search", type=int, default=150)
    a.add_argument("--limit-products", type=int, default=0)
    args = a.parse_args()
    from transformers import AutoModel, AutoTokenizer

    from common import DEVICE
    from train_retriever import embed_all

    searches = [s for s in (HERE / "home_searches.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
    cols = ["product_id", "product_title", "product_brand"]
    prod = pq.read_table(
        DATA / "esci_products.parquet", columns=cols, filters=[("product_locale", "==", "us")]
    ).to_pandas()
    prod = prod[prod.product_title.fillna("").str.len().between(12, 250)]
    prod = prod[~prod.product_title.str.contains(SKIP)].drop_duplicates("product_title").reset_index(drop=True)
    if args.limit_products:
        prod = prod.head(args.limit_products)
    texts = product_text(prod, "short").tolist()
    path = str(OUT / "retriever")
    tok, model = AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).float().to(DEVICE)
    items, q = embed_all(model, tok, texts).cpu().numpy(), embed_all(model, tok, searches).cpu().numpy()
    words = Keywords(texts)
    keep: set[int] = set()
    for i, s in enumerate(searches):
        keep.update(words.search(s, args.per_search))
        keep.update(np.argpartition(-(items @ q[i]), min(args.per_search, len(items) - 1))[: args.per_search].tolist())
    rows = sorted(keep)

    # The stored vectors come from the shrunk retriever, the same file that will embed the queries
    small = Retriever(OUT / "models" / "retriever")
    chosen = [texts[i] for i in rows]
    vectors = np.concatenate([small.embed(chosen[i : i + 64]) for i in range(0, len(chosen), 64)])
    scale = 127 / np.abs(vectors).max()
    np.round(vectors * scale).astype(np.int8).tofile(OUT / "vectors.bin")
    table = prod.iloc[rows][["product_title", "product_brand"]].fillna("").astype(str)
    clean = [[" ".join(t.split()), " ".join(b.split())] for t, b in table.itertuples(index=False)]
    (OUT / "products.json").write_text(json.dumps(clean, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (OUT / "ids.json").write_text(json.dumps(prod.product_id.iloc[rows].tolist()))
    print(len(prod), "products ->", len(rows), "for", len(searches), "searches", flush=True)


if __name__ == "__main__":
    main()
