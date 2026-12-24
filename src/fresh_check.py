"""Check the negation feature on queries nobody looked at.

The feature was designed after reading the failures in reports/failures.md, which come
from the test queries. To be fair, this script scores 2,000 other test queries that
were never loaded before (different seed, the first sample removed), using rankers
trained on the same training queries as rank.py.

Run: python src/fresh_check.py   (after rank.py, which writes data/scored.parquet)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import rank

FRESH_SEED = 2027
N_FRESH = 2000


def load_fresh(used: set) -> pd.DataFrame:
    ex = pd.read_parquet(
        rank.DATA / "esci_examples.parquet",
        columns=["query_id", "query", "product_id", "product_locale", "esci_label", "small_version", "split"],
        filters=[("small_version", "==", 1), ("product_locale", "==", "us"), ("split", "==", "test")],
    )
    pool = np.sort(np.array([q for q in ex.query_id.unique() if q not in used]))
    pick = np.random.default_rng(FRESH_SEED).choice(pool, size=min(N_FRESH, len(pool)), replace=False)
    ex = ex[ex.query_id.isin(pick)]
    prod = pq.read_table(
        rank.DATA / "esci_products.parquet",
        columns=["product_id", "product_title", "product_brand", "product_locale"],
        filters=[("product_locale", "==", "us")],
    ).to_pandas()
    prod = prod[prod.product_id.isin(set(ex.product_id))].drop(columns="product_locale")
    df = ex.merge(prod, on="product_id", how="left")
    df["product_title"] = df.product_title.fillna("")
    df["product_brand"] = df.product_brand.fillna("")
    df["gain"] = df.esci_label.map(rank.GAIN)
    return df.reset_index(drop=True)


def main() -> None:
    old = rank.text_features(pd.read_parquet(rank.CACHE))
    train = old[old.split == "train"].copy()
    fresh = rank.text_features(load_fresh(set(old.query_id)))
    titles = pd.concat([old, fresh]).drop_duplicates("product_id").product_title.tolist()
    fresh["bm25"] = rank.bm25_scores(fresh, titles)
    fresh["embed"] = rank.embed_scores(fresh)
    fresh["lgbm_base"] = rank.train_lgbm(train, rank.BASE_FEATURES).predict(fresh[rank.BASE_FEATURES])
    fresh["lgbm"] = rank.train_lgbm(train).predict(fresh[rank.FEATURES])

    neg_q = fresh.loc[fresh["query"].map(lambda q: bool(rank.negated_words(q))), "query_id"].unique()
    out = {"n_fresh_queries": int(fresh.query_id.nunique()), "overlap_with_first_test_sample": 0}
    for name, part in (("all", fresh), ("negation", fresh[fresh.query_id.isin(neg_q)])):
        b, a = rank.per_query_ndcg(part, "lgbm_base"), rank.per_query_ndcg(part, "lgbm")
        d = (a - b.reindex(a.index)).dropna().to_numpy()
        lo, hi = rank.bootstrap(d)
        out[name] = {
            "n_queries": len(d),
            "before": round(float(b.mean()), 4),
            "after": round(float(a.mean()), 4),
            "gap": round(float(d.mean()), 4),
            "ci_low": round(lo, 4),
            "ci_high": round(hi, 4),
        }
    (rank.REPORTS / "fresh_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
