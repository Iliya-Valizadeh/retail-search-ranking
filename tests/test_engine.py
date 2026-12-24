"""The search engine without its models: words, mixing, the watcher and the web service."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "service"))
pytest.importorskip("onnxruntime")

import engine as e  # noqa: E402
import watch as w  # noqa: E402


def test_rare_word_beats_common_word():
    k = e.Keywords(["red drill", "red paint", "red tape", "blue tape"])
    assert k.search("red drill", 1) == [0]


def test_words_nobody_sells_find_nothing():
    assert e.Keywords(["red drill"]).search("banana", 5) == []


def test_repeated_query_word_counts_once():
    k = e.Keywords(["drill", "saw drill", "saw saw"])
    assert k.search("drill drill drill saw", 3) == k.search("drill saw", 3)


def test_mix_rewards_products_on_both_lists():
    assert e.mix([[7, 1, 2], [3, 1, 9]], 2) == [1, 3]


def test_mix_breaks_ties_the_same_way_every_time():
    assert e.mix([[5], [4]], 2) == [4, 5]


@pytest.fixture
def baseline():
    rng = np.random.default_rng(0)
    return w.make_baseline(
        [{"words": int(n), "best": float(s)} for n, s in zip(rng.integers(1, 7, 500), rng.normal(3, 2, 500))]
    )


def fill(watch, seed, words=(1, 7), best=3.0, n=400):
    rng = np.random.default_rng(seed)
    for a, b in zip(rng.integers(*words, n), rng.normal(best, 2, n)):
        watch.add(int(a), float(b), 10.0)
    return watch.report()


def test_same_kind_of_searches_stay_quiet(baseline):
    assert fill(w.Watch(baseline), 1)["look_at_this"] is False


def test_much_less_sure_model_raises_the_flag(baseline):
    assert fill(w.Watch(baseline), 2, best=-1.0)["look_at_this"] is True


def test_much_longer_searches_raise_the_flag(baseline):
    assert fill(w.Watch(baseline), 3, words=(8, 15))["look_at_this"] is True


def test_few_searches_say_nothing(baseline):
    assert "psi" not in fill(w.Watch(baseline), 4, n=50)


def test_psi_is_zero_when_nothing_changed():
    s = w.shares([1, 2, 3, 4], [2.5])
    assert w.psi(s, s) == 0


class FakeEngine:
    products = [["Drill", "A"], ["Saw", ""], ["Tape", "B"]]

    def __init__(self, *_, **__):
        pass

    def search(self, q, k=10):
        return {"ids": [2, 0][:k], "best": 1.5, "ms": 3.0}

    def similar(self, i, k=6):
        return [j for j in range(3) if j != i]


@pytest.fixture
def client(monkeypatch, tmp_path, baseline):
    testclient = pytest.importorskip("fastapi.testclient")
    import app

    (tmp_path / "baseline.json").write_text(json.dumps(baseline))
    monkeypatch.setattr(app, "Engine", FakeEngine)
    monkeypatch.setattr(app, "ASSETS", tmp_path)
    with testclient.TestClient(app.app) as c:
        yield c


def test_search_returns_products_in_order(client):
    r = client.get("/search", params={"q": "tape"}).json()
    assert [x["title"] for x in r["results"]] == ["Tape", "Drill"]


@pytest.mark.parametrize("q", ["", "?!", "x" * 121])
def test_bad_searches_are_refused(client, q):
    assert client.get("/search", params={"q": q}).status_code == 422


def test_unknown_product_is_a_404(client):
    assert client.get("/similar/99").status_code == 404
    assert client.get("/similar/-1").status_code == 404


def test_metrics_never_hold_the_search_text(client):
    client.get("/search", params={"q": "very private words"})
    assert client.get("/metrics").json()["searches"] == 1
    assert "private" not in client.get("/metrics").text
