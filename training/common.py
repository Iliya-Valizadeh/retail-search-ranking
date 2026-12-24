"""Shared pieces for the neural rankers: data, model input and scoring."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parent / "service")]
import rank  # noqa: E402

DATA = Path(os.environ.get("ESCI_DATA", rank.DATA))
OUT = Path(os.environ.get("RUN_OUT", HERE / "out"))
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_PRODUCTS = 16  # products per query in one training step
TAGS = re.compile(r"<[^>]+>|\s+")


def product_text(p: pd.DataFrame, kind: str) -> pd.Series:
    """'short' is title and brand. 'full' adds colour and the bullet points."""
    short = p.product_title.fillna("") + " | " + p.product_brand.fillna("")
    if kind == "short":
        return short
    bullets = p.product_bullet_point.fillna("").str.slice(0, 1500)
    return short + " | " + p.product_color.fillna("") + " | " + bullets.map(lambda s: TAGS.sub(" ", s))


def load(roles: list[str], limit: int = 0) -> pd.DataFrame:
    """Judged pairs for the asked roles. The closed test must be asked for by name."""
    split = pd.read_csv(HERE / "splits.csv")
    split = split[split.role.isin(roles)]
    if limit:
        split = split.groupby("role").head(limit)
    ex = pd.read_parquet(
        DATA / "esci_examples.parquet",
        columns=["query_id", "query", "product_id", "esci_label"],
        filters=[("small_version", "==", 1), ("product_locale", "==", "us")],
    )
    df = ex.merge(split, on="query_id")
    df["gain"] = df.esci_label.map(rank.GAIN)
    cols = ["product_id", "product_title", "product_brand", "product_color", "product_bullet_point"]
    prod = pq.read_table(
        DATA / "esci_products.parquet",
        columns=cols,
        filters=[("product_locale", "==", "us"), ("product_id", "in", list(set(df.product_id)))],
    ).to_pandas()
    for kind in ("short", "full"):
        prod[kind] = product_text(prod, kind)
    df = df.merge(prod[["product_id", "short", "full"]], on="product_id", how="left")
    return df.sort_values(["query_id", "product_id"]).reset_index(drop=True)


class Pairs:
    """Query and product word pieces, joined into model input one batch at a time."""

    def __init__(self, df: pd.DataFrame, tok, text: str, max_len: int):
        self.tok, self.max_len = tok, max_len
        self.q_row, queries = pd.factorize(df["query"])
        self.p_row, products = pd.factorize(df[text])
        self.q = self._pieces(list(queries), 32)
        self.p = self._pieces(list(products), max_len)
        self.length = np.array([len(self.q[a]) + len(self.p[b]) for a, b in zip(self.q_row, self.p_row)])

    def _pieces(self, texts: list[str], max_len: int) -> list[list[int]]:
        out: list[list[int]] = []
        for i in range(0, len(texts), 20000):
            enc = self.tok(texts[i : i + 20000], add_special_tokens=False, truncation=True, max_length=max_len)
            out.extend(enc["input_ids"])
        return out

    def batch(self, idx: np.ndarray) -> dict[str, torch.Tensor]:
        cls, sep, pad = self.tok.cls_token_id, self.tok.sep_token_id, self.tok.pad_token_id
        rows, types = [], []
        for i in idx:
            q, p = self.q[self.q_row[i]], self.p[self.p_row[i]]
            p = p[: self.max_len - len(q) - 3]
            rows.append([cls, *q, sep, *p, sep])
            types.append([0] * (len(q) + 2) + [1] * (len(p) + 1))
        width = max(map(len, rows))
        ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows])
        mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows])
        kind = torch.tensor([t + [0] * (width - len(t)) for t in types])
        return {k: v.to(DEVICE) for k, v in (("input_ids", ids), ("attention_mask", mask), ("token_type_ids", kind))}


@torch.no_grad()
def predict(model, data: Pairs, batch_size: int = 512) -> np.ndarray:
    """One score per pair. Similar lengths go together so little time is spent on padding."""
    model.eval()
    order = np.argsort(-data.length)
    out = np.zeros(len(order), dtype=np.float32)
    for i in range(0, len(order), batch_size):
        idx = order[i : i + batch_size]
        with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
            out[idx] = model(**data.batch(idx)).logits[:, 0].float().cpu().numpy()
    return out


def ndcg(df: pd.DataFrame, scores: np.ndarray) -> pd.Series:
    """NDCG@10 for each query, scored the same way as every other ranker in this repo."""
    return rank.per_query_ndcg(df.assign(score=scores), "score")
