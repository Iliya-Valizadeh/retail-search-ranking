"""The search engine: find candidates two ways, mix them, then put the best on top.

  1. keywords   BM25 over the product titles
  2. meaning    the query becomes a vector and the closest product vectors win
  3. mix        products high on both lists move up
  4. rerank     a small transformer reads the query with each of the top products

Only numpy, onnxruntime and tokenizers are needed. web/engine.js does the same steps in
the browser, and a test checks that both give the same answers.
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

TOKEN = re.compile(r"[a-z0-9]+")
K1, B = 1.5, 0.75
CANDIDATES = 50  # taken from each list
RERANK = 32  # read by the transformer


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class Keywords:
    """BM25: rare words count more, repeated words count a little more, long titles count less."""

    def __init__(self, titles: list[str]):
        self.index: dict[str, list[tuple[int, int]]] = {}
        length = np.zeros(len(titles))
        for i, t in enumerate(titles):
            words = tokens(t)
            length[i] = len(words)
            for w, n in Counter(words).items():
                self.index.setdefault(w, []).append((i, n))
        self.n, self.penalty = len(titles), K1 * (1 - B + B * length / max(length.mean(), 1))

    def search(self, query: str, k: int) -> list[int]:
        score: dict[int, float] = {}
        for w in dict.fromkeys(tokens(query)):
            hits = self.index.get(w, [])
            idf = math.log(1 + (self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for i, n in hits:
                score[i] = score.get(i, 0.0) + idf * n * (K1 + 1) / (n + self.penalty[i])
        return sorted(score, key=lambda i: (-score[i], i))[:k]


def mix(lists: list[list[int]], k: int) -> list[int]:
    """Reciprocal rank fusion: each list gives a product 1 / (60 + its place)."""
    points: dict[int, float] = {}
    for row in lists:
        for place, i in enumerate(row, start=1):
            points[i] = points.get(i, 0.0) + 1 / (60 + place)
    return sorted(points, key=lambda i: (-points[i], i))[:k]


class Model:
    """A shrunk transformer and the tokenizer that belongs to it."""

    def __init__(self, folder: Path, max_len: int, threads: int = 0):
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_truncation(max_len, strategy="only_second" if folder.name == "reranker" else "longest_first")
        self.tok.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.net = ort.InferenceSession(
            str(folder / "onnx" / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
        )

    def run(self, batch) -> tuple[np.ndarray, np.ndarray]:
        enc = self.tok.encode_batch(batch)
        feed = {
            "input_ids": [e.ids for e in enc],
            "attention_mask": [e.attention_mask for e in enc],
            "token_type_ids": [e.type_ids for e in enc],
        }
        x = {k: np.array(v, dtype=np.int64) for k, v in feed.items()}
        return self.net.run(None, x)[0], x["attention_mask"]


class Reranker(Model):
    def __init__(self, folder: Path, threads: int = 0):
        super().__init__(Path(folder), 96, threads)

    def score_pairs(self, queries: list[str], products: list[str], batch: int = 16) -> np.ndarray:
        """Pairs of similar length go together, so short ones are not slowed by long ones."""
        order = np.argsort([len(q) + len(p) for q, p in zip(queries, products)], kind="stable")
        out = np.zeros(len(order), dtype=np.float32)
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            out[idx] = self.run([(queries[j], products[j]) for j in idx])[0][:, 0]
        return out


class Retriever(Model):
    def __init__(self, folder: Path, threads: int = 0):
        super().__init__(Path(folder), 64, threads)

    def embed(self, texts: list[str]) -> np.ndarray:
        words, mask = self.run(texts)
        v = (words * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Engine:
    def __init__(self, assets: Path, threads: int = 0):
        self.products = json.loads((assets / "products.json").read_text(encoding="utf-8"))
        self.titles = [f"{t} | {b}" for t, b in self.products]
        self.vectors = np.fromfile(assets / "vectors.bin", dtype=np.int8).reshape(len(self.products), -1)
        self.unit = self.vectors.astype(np.float32)
        self.unit /= np.linalg.norm(self.unit, axis=1, keepdims=True)  # rounding left them a little uneven
        self.keywords = Keywords(self.titles)
        self.retriever = Retriever(assets / "models" / "retriever", threads)
        self.reranker = Reranker(assets / "models" / "reranker", threads)

    def nearest(self, vector: np.ndarray, k: int) -> list[int]:
        score = self.unit @ vector.astype(np.float32)
        top = np.argpartition(-score, min(k, len(score) - 1))[:k]
        return top[np.lexsort((top, -score[top]))].tolist()

    def scored(self, query: str) -> tuple[list[int], np.ndarray]:
        """The products both lists agree on most, and what the ranker thinks of each."""
        words = self.keywords.search(query, CANDIDATES)
        meaning = self.nearest(self.retriever.embed([query])[0], CANDIDATES)
        found = mix([words, meaning], RERANK)
        return found, self.reranker.score_pairs([query] * len(found), [self.titles[i] for i in found])

    def search(self, query: str, k: int = 10) -> dict:
        start = time.perf_counter()
        found, score = self.scored(query)
        best = [found[j] for j in np.lexsort((np.arange(len(found)), -score))][:k]
        return {"ids": best, "best": round(float(score.max()), 3), "ms": round((time.perf_counter() - start) * 1000, 1)}

    def similar(self, i: int, k: int = 6) -> list[int]:
        return [j for j in self.nearest(self.unit[i], k + 1) if j != i][:k]
