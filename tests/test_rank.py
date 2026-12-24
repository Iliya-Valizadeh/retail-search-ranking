import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import rank


def test_ndcg_perfect_and_worst_order():
    assert rank.ndcg_at_k(np.array([1.0, 0.1, 0.0])) == pytest.approx(1.0)
    assert rank.ndcg_at_k(np.array([0.0, 0.1, 1.0])) < 0.6
    assert np.isnan(rank.ndcg_at_k(np.array([0.0, 0.0])))


def test_ndcg_matches_hand_calculation():
    g = np.array([0.1, 1.0])
    dcg = 0.1 / np.log2(2) + 1.0 / np.log2(3)
    idcg = 1.0 / np.log2(2) + 0.1 / np.log2(3)
    assert rank.ndcg_at_k(g) == pytest.approx(dcg / idcg)


def _toy():
    return pd.DataFrame(
        {
            "query_id": [1, 1, 1, 2, 2],
            "query": ["red drill 20v", "red drill 20v", "red drill 20v", "oak shelf", "oak shelf"],
            "product_id": ["a", "b", "c", "d", "e"],
            "product_title": ["DeWalt 20V red drill", "Blue hammer", "Drill bit set", "Oak wall shelf", "Pine box"],
            "product_brand": ["DeWalt", "Stanley", "", "", "Acme"],
            "esci_label": ["E", "I", "C", "E", "I"],
        }
    ).assign(gain=lambda d: d.esci_label.map(rank.GAIN))


def test_text_features():
    f = rank.text_features(_toy())
    assert f.loc[0, "query_cover"] == pytest.approx(1.0)
    assert f.loc[1, "query_cover"] == 0
    assert f.loc[0, "has_number_match"] == 1
    assert f.brand_in_query.sum() == 0


def test_bm25_prefers_the_matching_title():
    df = _toy()
    s = rank.bm25_scores(df, df.product_title.tolist())
    assert s[0] > s[2] > s[1] == 0
    assert s[3] > s[4]


def test_per_query_ndcg_uses_scores_and_breaks_ties_stably():
    df = _toy().assign(score=[3, 1, 2, 1, 0])
    s = rank.per_query_ndcg(df, "score")
    assert s.loc[1] == pytest.approx(1.0) and s.loc[2] == pytest.approx(1.0)
    flat = rank.per_query_ndcg(df.assign(score=0), "score")
    assert flat.loc[2] == pytest.approx(1.0)


def test_bootstrap_interval_contains_the_mean():
    v = np.random.default_rng(0).normal(0.5, 0.1, 400)
    lo, hi = rank.bootstrap(v)
    assert lo < v.mean() < hi and hi - lo < 0.05


def test_lgbm_learns_a_clear_signal():
    pytest.importorskip("lightgbm")
    rng = np.random.default_rng(1)
    rows = []
    for q in range(60):
        for p in range(10):
            lab = rng.choice(list("ESCI"))
            good = {"E": 3, "S": 2, "C": 1, "I": 0}[lab]
            rows.append(
                {
                    "query_id": q,
                    "product_id": f"{q}-{p}",
                    "esci_label": lab,
                    **{f: rng.random() for f in rank.FEATURES},
                    "bm25": good + rng.random(),
                }
            )
    df = pd.DataFrame(rows).assign(gain=lambda d: d.esci_label.map(rank.GAIN))
    m = rank.train_lgbm(df)
    df["lgbm"] = m.predict(df[rank.FEATURES])
    assert rank.per_query_ndcg(df, "lgbm").mean() > 0.95


def test_negated_words():
    assert rank.negated_words("laptop not chromebook") == {"chromebook"}
    assert rank.negated_words("pcr strips without caps low") == {"caps", "low"}
    assert rank.negated_words("red drill") == set()


def test_negation_feature_flags_excluded_word():
    df = pd.DataFrame(
        {
            "query": ["laptop not chromebook"] * 2,
            "product_title": ["Acer Chromebook 14", "Dell laptop 15"],
            "product_brand": ["", ""],
        }
    )
    f = rank.text_features(df)
    assert f.negated_word_in_title.tolist() == [1, 0]


def test_paired_gap_is_a_mean_difference_with_interval():
    a = pd.Series([0.9, 0.8, 0.7, 0.6], index=[1, 2, 3, 4])
    b = pd.Series([0.8, 0.7, 0.6, 0.5, 0.1], index=[1, 2, 3, 4, 5])
    g = rank.paired_gap(a, b)
    assert g["gap"] == pytest.approx(0.1)
    assert g["ci_low"] == pytest.approx(0.1) and g["ci_high"] == pytest.approx(0.1)
