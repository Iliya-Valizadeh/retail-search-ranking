"""Product search ranking on Amazon's public Shopping Queries data (ESCI).

Task: for each shopping query, put the judged products in the best order. This is
Task 1 of the ESCI benchmark. Every query comes with about 20 products that people
labelled Exact, Substitute, Complement or Irrelevant.

Four rankers are compared on the same held-out queries:
  random     products in random order (the floor)
  bm25       keyword match between the query and the product title
  embed      sentence embedding similarity (all-MiniLM-L6-v2, run locally)
  lgbm       LightGBM LambdaRank on the scores above plus simple text features

Metric: NDCG@10 with the gains from the ESCI paper (E 1.0, S 0.1, C 0.01, I 0).
Each number has a 95% bootstrap interval over queries, and the paired gap of lgbm
over bm25 has its own interval.

Run: python src/rank.py   (writes reports/metrics.json and reports/failures.md)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
SEED = 7
N_TRAIN_QUERIES = 3000
N_TEST_QUERIES = 2000
GAIN = {"E": 1.0, "S": 0.1, "C": 0.01, "I": 0.0}
TOKEN = re.compile(r"[a-z0-9]+")
BASE_FEATURES = ["bm25", "embed", "overlap", "query_cover", "title_len", "brand_in_query", "has_number_match"]
FEATURES = BASE_FEATURES + ["negated_word_in_title"]
NEGATORS = {"not", "without", "no", "non", "except"}
CACHE = DATA / "scored.parquet"


def tokens(text: str) -> list[str]:
    return TOKEN.findall(str(text).lower())


def load(n_train: int = N_TRAIN_QUERIES, n_test: int = N_TEST_QUERIES) -> pd.DataFrame:
    ex = pd.read_parquet(
        DATA / "esci_examples.parquet",
        columns=["query_id", "query", "product_id", "product_locale", "esci_label", "small_version", "split"],
        filters=[("small_version", "==", 1), ("product_locale", "==", "us")],
    )
    rng = np.random.default_rng(SEED)
    keep = []
    for split, n in (("train", n_train), ("test", n_test)):
        q = np.sort(ex.loc[ex.split == split, "query_id"].unique())
        keep.append(rng.choice(q, size=min(n, len(q)), replace=False))
    ex = ex[ex.query_id.isin(np.concatenate(keep))]
    ids = set(ex.product_id)
    prod = pq.read_table(
        DATA / "esci_products.parquet",
        columns=["product_id", "product_title", "product_brand", "product_locale"],
        filters=[("product_locale", "==", "us")],
    ).to_pandas()
    prod = prod[prod.product_id.isin(ids)].drop(columns="product_locale")
    df = ex.merge(prod, on="product_id", how="left")
    df["product_title"] = df.product_title.fillna("")
    df["product_brand"] = df.product_brand.fillna("")
    df["gain"] = df.esci_label.map(GAIN)
    return df.reset_index(drop=True)


def text_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    qt = out["query"].map(lambda s: set(tokens(s)))
    tt = out["product_title"].map(lambda s: set(tokens(s)))
    inter = [len(a & b) for a, b in zip(qt, tt)]
    out["overlap"] = [i / max(len(b), 1) for i, b in zip(inter, tt)]
    out["query_cover"] = [i / max(len(a), 1) for i, a in zip(inter, qt)]
    out["title_len"] = tt.map(len)
    out["brand_in_query"] = [
        int(bool(b) and str(b).lower() in str(q).lower()) for b, q in zip(out.product_brand, out["query"])
    ]
    nums_q = out["query"].map(lambda s: set(re.findall(r"\d+", str(s))))
    nums_t = out["product_title"].map(lambda s: set(re.findall(r"\d+", str(s))))
    out["has_number_match"] = [int(bool(a & b)) for a, b in zip(nums_q, nums_t)]
    neg = out["query"].map(negated_words)
    out["negated_word_in_title"] = [int(bool(n & t)) for n, t in zip(neg, tt)]
    return out


def negated_words(query: str) -> set[str]:
    """Words the shopper asked to exclude: the one or two words after not, without, no."""
    t = tokens(query)
    out: set[str] = set()
    for i, w in enumerate(t):
        if w in NEGATORS:
            out.update(x for x in t[i + 1 : i + 3] if x not in NEGATORS)
    return out


def bm25_scores(df: pd.DataFrame, corpus_titles: list[str]) -> np.ndarray:
    """BM25 of each query against each candidate title, with word weights (IDF) taken
    from all titles in the sample so rare words count for more."""
    from rank_bm25 import BM25Okapi

    bm = BM25Okapi([tokens(t) or ["_"] for t in corpus_titles])
    idf, k1, b, avg = bm.idf, bm.k1, bm.b, bm.avgdl
    scores = np.zeros(len(df))
    for i, (q, t) in enumerate(zip(df["query"], df["product_title"])):
        tt = tokens(t)
        dl = len(tt) or 1
        s = 0.0
        for w in set(tokens(q)):
            f = tt.count(w)
            if f:
                s += idf.get(w, 0.0) * f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avg))
        scores[i] = s
    return scores


def embed_scores(df: pd.DataFrame, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> np.ndarray:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device="cpu")
    qs = df["query"].unique().tolist()
    ts = df["product_title"].unique().tolist()
    qv = dict(zip(qs, model.encode(qs, batch_size=128, normalize_embeddings=True, show_progress_bar=False)))
    tv = dict(zip(ts, model.encode(ts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)))
    return np.array([float(qv[q] @ tv[t]) for q, t in zip(df["query"], df["product_title"])])


def ndcg_at_k(gains_in_rank_order: np.ndarray, k: int = 10) -> float:
    g = np.asarray(gains_in_rank_order, dtype=float)
    disc = 1.0 / np.log2(np.arange(2, min(k, len(g)) + 2))
    dcg = float((g[:k] * disc).sum())
    ideal = float((np.sort(g)[::-1][:k] * disc).sum())
    return dcg / ideal if ideal > 0 else float("nan")


def per_query_ndcg(df: pd.DataFrame, score_col: str, k: int = 10) -> pd.Series:
    def one(g: pd.DataFrame) -> float:
        order = np.lexsort((g.product_id.to_numpy(), -g[score_col].to_numpy()))
        return ndcg_at_k(g.gain.to_numpy()[order], k)

    s = df.groupby("query_id")[[score_col, "gain", "product_id"]].apply(one)
    return s.dropna()


def bootstrap(values: np.ndarray, n: int = 1000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    means = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_gap(a: pd.Series, b: pd.Series) -> dict:
    """Mean per-query NDCG difference a minus b with a paired bootstrap 95% interval."""
    common = a.index.intersection(b.index)
    diff = (a[common] - b[common]).to_numpy()
    lo, hi = bootstrap(diff)
    return {"gap": round(float(diff.mean()), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}


def train_lgbm(train: pd.DataFrame, features: list[str] | None = None):
    import lightgbm as lgb

    train = train.sort_values("query_id")
    label = train.esci_label.map({"E": 3, "S": 2, "C": 1, "I": 0}).to_numpy()
    groups = train.groupby("query_id", sort=True).size().to_numpy()
    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=20,
        random_state=SEED,
        verbose=-1,
    )
    model.fit(train[features or FEATURES], label, group=groups)
    return model


def failures(test: pd.DataFrame, n: int = 12) -> str:
    q = per_query_ndcg(test, "lgbm").sort_values()
    lines = [
        "# Queries the best model ranks worst",
        "",
        "Lowest NDCG@10 for the LightGBM ranker on the test queries. Top 3 shown with labels.",
        "",
    ]
    for qid in q.index[:n]:
        g = test[test.query_id == qid].sort_values("lgbm", ascending=False)
        lines.append(f"## {g['query'].iloc[0]!r} (NDCG@10 {q[qid]:.2f})")
        for _, r in g.head(3).iterrows():
            lines.append(f"- {r.esci_label}: {r.product_title[:90]}")
        best = g[g.esci_label == "E"].head(1)
        if len(best):
            lines.append(f"- an Exact match ranked lower: {best.product_title.iloc[0][:90]}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    REPORTS.mkdir(exist_ok=True)
    if CACHE.exists():
        df = text_features(pd.read_parquet(CACHE))
    else:
        df = text_features(load())
        df["bm25"] = bm25_scores(df, df.drop_duplicates("product_id").product_title.tolist())
        df["embed"] = embed_scores(df)
        df.drop(columns=[c for c in df.columns if c in FEATURES and c not in ("bm25", "embed")]).to_parquet(CACHE)
    df["random"] = np.random.default_rng(SEED).random(len(df))
    train, test = df[df.split == "train"].copy(), df[df.split == "test"].copy()
    base = train_lgbm(train, BASE_FEATURES)
    test["lgbm_base"] = base.predict(test[BASE_FEATURES])
    model = train_lgbm(train)
    test["lgbm"] = model.predict(test[FEATURES])

    res = {
        "n_train_queries": int(train.query_id.nunique()),
        "n_test_queries": int(test.query_id.nunique()),
        "n_test_pairs": len(test),
        "gains": GAIN,
        "k": 10,
        "models": {},
    }
    per = {}
    for m in ["random", "bm25", "embed", "lgbm"]:
        per[m] = per_query_ndcg(test, m)
        lo, hi = bootstrap(per[m].to_numpy())
        res["models"][m] = {"ndcg10": round(float(per[m].mean()), 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
    res["gap_lgbm_minus_bm25"] = paired_gap(per["lgbm"], per["bm25"])
    res["gap_lgbm_minus_embed"] = paired_gap(per["lgbm"], per["embed"])
    neg_q = test.loc[test["query"].map(lambda q: bool(negated_words(q))), "query_id"].unique()
    nb = per_query_ndcg(test[test.query_id.isin(neg_q)], "lgbm_base")
    nn = per_query_ndcg(test[test.query_id.isin(neg_q)], "lgbm")
    d = (nn - nb.reindex(nn.index)).dropna().to_numpy()
    lo, hi = bootstrap(d) if len(d) else (float("nan"), float("nan"))
    res["negation_fix"] = {
        "n_negation_queries": len(d),
        "ndcg10_before": round(float(nb.mean()), 4),
        "ndcg10_after": round(float(nn.mean()), 4),
        "gap": round(float(d.mean()), 4) if len(d) else None,
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "all_queries_before": round(float(per_query_ndcg(test, "lgbm_base").mean()), 4),
    }
    imp = dict(zip(FEATURES, model.booster_.feature_importance("gain").round(1).tolist()))
    res["feature_gain"] = imp
    (REPORTS / "metrics.json").write_text(json.dumps(res, indent=2))
    (REPORTS / "failures.md").write_text(failures(test))
    print(json.dumps(res["models"]), json.dumps(res["gap_lgbm_minus_bm25"]), json.dumps(res["negation_fix"]))


if __name__ == "__main__":
    main()
