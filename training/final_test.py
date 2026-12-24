"""Score the closed test once. Every choice was made before this file ran.

Run: python training/final_test.py --student student_2_layers   (writes out/final.json)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DEVICE, OUT, Pairs, load, ndcg, predict, rank
from engine import Reranker
from train_retriever import BASE, score_pairs


def ready_made(df: pd.DataFrame) -> np.ndarray:
    from transformers import AutoModel

    return score_pairs(AutoModel.from_pretrained(BASE).float().to(DEVICE), AutoTokenizer.from_pretrained(BASE), df)


def trained(df: pd.DataFrame, name: str, text: str, max_len: int) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(OUT / name)
    model = AutoModelForSequenceClassification.from_pretrained(OUT / name).float().to(DEVICE)
    return predict(model, Pairs(df, tok, text, max_len))


def boosted_trees(fit: pd.DataFrame, practice: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """The repo's first ranker, now with six times the training queries and tuned settings."""
    import lightgbm as lgb

    y = fit.esci_label.map({"E": 3, "S": 2, "C": 1, "I": 0}).to_numpy()
    groups = fit.groupby("query_id", sort=True).size().to_numpy()
    best: tuple[float, dict, object] = (-1.0, {}, None)
    for trees in (300, 1000):
        for leaves in (31, 127):
            m = lgb.LGBMRanker(
                objective="lambdarank",
                n_estimators=trees,
                learning_rate=0.05,
                num_leaves=leaves,
                min_child_samples=20,
                random_state=rank.SEED,
                verbose=-1,
            )
            m.fit(fit[rank.FEATURES], y, group=groups)
            score = float(ndcg(practice, m.predict(practice[rank.FEATURES])).mean())
            print("LightGBM", trees, "trees", leaves, "leaves, practice", round(score, 4), flush=True)
            if score > best[0]:
                best = (score, {"trees": trees, "leaves": leaves, "practice_ndcg10": round(score, 4)}, m)
    return best[2].predict(test[rank.FEATURES]), best[1]


def worst(test: pd.DataFrame, col: str, n: int = 30) -> str:
    q = ndcg(test, test[col].to_numpy()).sort_values()
    lines = [
        "# Searches the shipped model ranks worst",
        "",
        f"The {n} lowest scores on the closed test, with its top 3.",
        "",
    ]
    for qid in q.index[:n]:
        g = test[test.query_id == qid].sort_values(col, ascending=False)
        lines.append(f"## {g['query'].iloc[0]!r} ({q[qid]:.2f})")
        lines += [f"- {r.esci_label}: {str(r.short)[:100]}" for r in g.head(3).itertuples()]
        exact = g[g.esci_label == "E"]
        lines += [f"- an Exact product it ranked lower: {str(exact.short.iloc[0])[:100]}", ""] if len(exact) else [""]
    return "\n".join(lines)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--student", required=True)
    a.add_argument("--teacher", required=True)
    a.add_argument("--teacher-text", default="full")
    a.add_argument("--rehearse", action="store_true", help="use the practice queries instead, to test this file")
    args = a.parse_args()
    role = "practice" if args.rehearse else "closed_test"
    df = load(["fit", "practice", role] if role != "practice" else ["fit", "practice"])
    df["product_title"], df["product_brand"] = (
        df.short.str.rsplit(" | ", n=1).str[0],
        df.short.str.rsplit(" | ", n=1).str[1],
    )
    df = rank.text_features(df)
    df["bm25"] = rank.bm25_scores(df, df.drop_duplicates("product_id").product_title.tolist())
    df["embed"] = ready_made(df)
    fit, practice, test = (df[df.role == r].reset_index(drop=True) for r in ("fit", "practice", role))

    test["random"] = np.random.default_rng(rank.SEED).random(len(test))
    test["lgbm"], settings = boosted_trees(fit, practice, test)
    test["teacher"] = trained(test, args.teacher, args.teacher_text, 256 if args.teacher_text == "full" else 96)
    test["student"] = trained(test, args.student, "short", 96)
    test["shipped"] = Reranker(OUT / "models" / "reranker").score_pairs(test["query"].tolist(), test["short"].tolist())

    labels = {
        "random": "Random order",
        "bm25": "Keyword match (BM25)",
        "embed": "Ready made embeddings",
        "lgbm": "LightGBM on all signals",
        "shipped": "Small transformer, as shipped",
        "student": "Small transformer, full size file",
        "teacher": "Big transformer (the teacher)",
    }
    per = {c: ndcg(test, test[c].to_numpy()) for c in labels}
    table = []
    for c, label in labels.items():
        lo, hi = rank.bootstrap(per[c].to_numpy())
        table.append(
            {
                "key": c,
                "label": label,
                "ndcg10": round(float(per[c].mean()), 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
            }
        )

    known = set(fit.product_id)
    share_new = test.groupby("query_id").product_id.apply(lambda s: float((~s.isin(known)).mean()))
    negated = test.groupby("query_id")["query"].first().map(lambda q: bool(rank.negated_words(q)))
    parts = {"all_products_new": share_new.index[share_new == 1.0], "says_not_or_without": negated.index[negated]}
    res = {
        "role": role,
        "queries": len(per["shipped"]),
        "pairs": len(test),
        "student": args.student,
        "teacher": args.teacher,
        "lightgbm_settings": settings,
        "table": table,
        "gaps": {
            "shipped_minus_lightgbm": rank.paired_gap(per["shipped"], per["lgbm"]),
            "shipped_minus_keywords": rank.paired_gap(per["shipped"], per["bm25"]),
            "shipped_minus_ready_made": rank.paired_gap(per["shipped"], per["embed"]),
            "teacher_minus_shipped": rank.paired_gap(per["teacher"], per["shipped"]),
            "shipped_minus_student": rank.paired_gap(per["shipped"], per["student"]),
        },
        "parts": {
            n: {
                "queries": len(ids),
                "shipped": round(float(per["shipped"].reindex(ids).mean()), 4),
                "lightgbm": round(float(per["lgbm"].reindex(ids).mean()), 4),
                "gap": rank.paired_gap(per["shipped"].reindex(ids).dropna(), per["lgbm"].reindex(ids).dropna()),
            }
            for n, ids in parts.items()
            if len(ids) > 20
        },
    }
    print(json.dumps(res, indent=1), flush=True)
    (OUT / f"final_{role}.json").write_text(json.dumps(res, indent=2))
    (OUT / f"worst_{role}.md").write_text(worst(test, "shipped"), encoding="utf-8")
    pd.DataFrame(per).to_csv(OUT / f"per_query_{role}.csv")


if __name__ == "__main__":
    main()
