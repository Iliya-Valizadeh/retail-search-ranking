"""Decide once which query is used for what, and write it down.

  fit          queries the models learn from
  practice     2,000 training queries kept aside to compare ideas
  seen_test    4,000 test queries already used by src/rank.py and src/fresh_check.py
  closed_test  the test queries nobody has looked at. Scored once, at the very end

A training query with the same words as any test query is dropped, so no model can
score well by remembering a query.

Run: python training/splits.py   (writes training/splits.csv)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import fresh_check  # noqa: E402
import rank  # noqa: E402

OUT = Path(__file__).resolve().parent / "splits.csv"
N_PRACTICE = 2000


def make(ex: pd.DataFrame, seen_test: set[int], seed: int = rank.SEED) -> pd.DataFrame:
    """One row per query with its role. ex needs query_id, query and split."""
    q = ex.drop_duplicates("query_id")[["query_id", "query", "split"]].copy()
    q["words"] = q["query"].map(lambda s: " ".join(rank.tokens(s)))
    test_words = set(q.loc[q.split == "test", "words"])
    train = q[(q.split == "train") & ~q.words.isin(test_words)]
    ids = np.sort(train.query_id.to_numpy())
    practice = set(np.random.default_rng(seed).choice(ids, size=min(N_PRACTICE, len(ids) // 5), replace=False))
    roles = {i: "practice" if i in practice else "fit" for i in ids}
    for i in q.loc[q.split == "test", "query_id"]:
        roles[i] = "seen_test" if i in seen_test else "closed_test"
    return pd.DataFrame(sorted(roles.items()), columns=["query_id", "role"])


def seen_test_ids(ex: pd.DataFrame) -> set[int]:
    """The two test samples the repo has already scored, rebuilt from their seeds."""
    rng = np.random.default_rng(rank.SEED)
    first: list[np.ndarray] = []
    for split, n in (("train", rank.N_TRAIN_QUERIES), ("test", rank.N_TEST_QUERIES)):
        ids = np.sort(ex.loc[ex.split == split, "query_id"].unique())
        first.append(rng.choice(ids, size=n, replace=False))
    used = set(np.concatenate(first))
    test = ex[ex.split == "test"]
    pool = np.sort(np.array([i for i in test.query_id.unique() if i not in used]))
    fresh = np.random.default_rng(fresh_check.FRESH_SEED).choice(pool, size=fresh_check.N_FRESH, replace=False)
    return set(first[1]) | set(fresh)


def main() -> None:
    ex = pd.read_parquet(
        rank.DATA / "esci_examples.parquet",
        columns=["query_id", "query", "split"],
        filters=[("small_version", "==", 1), ("product_locale", "==", "us")],
    )
    seen = seen_test_ids(ex)
    cached = pd.read_parquet(rank.CACHE, columns=["query_id", "split"])
    assert set(cached.loc[cached.split == "test", "query_id"]) <= seen, "first test sample was not rebuilt"
    out = make(ex, seen)
    out.to_csv(OUT, index=False, lineterminator="\n")
    print(out.role.value_counts().to_dict(), "dropped", ex.query_id.nunique() - len(out))


if __name__ == "__main__":
    main()
