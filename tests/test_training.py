"""The parts of training where a quiet mistake would spoil every result."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "training")]

import splits  # noqa: E402

SPLIT = pd.read_csv(ROOT / "training" / "splits.csv")


def test_each_query_has_one_role():
    assert SPLIT.query_id.is_unique
    assert SPLIT.role.value_counts().to_dict() == {
        "fit": 18879,
        "closed_test": 4956,
        "seen_test": 4000,
        "practice": 2000,
    }


def test_training_query_with_the_same_words_as_a_test_query_is_dropped():
    q = [(i, f"query {i}", "train") for i in range(20)] + [(100, "Query 3!", "test"), (101, "other", "test")]
    out = splits.make(pd.DataFrame(q, columns=["query_id", "query", "split"]), seen_test={101})
    roles = dict(zip(out.query_id, out.role))
    assert 3 not in roles
    assert roles[100] == "closed_test" and roles[101] == "seen_test"


def test_list_loss_is_lowest_when_the_exact_product_is_on_top():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from train_reranker import list_loss

    target = torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0])
    good, bad = torch.tensor([5.0, 0.0, 0.0, 5.0, 0.0]), torch.tensor([0.0, 5.0, 0.0, 0.0, 5.0])
    assert list_loss(good, target, [3, 2]) < list_loss(bad, target, [3, 2])


def test_list_loss_skips_queries_with_nothing_relevant():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from train_reranker import list_loss

    alone = list_loss(torch.tensor([2.0, 0.0]), torch.tensor([1.0, 0.0]), [2])
    both = list_loss(torch.tensor([2.0, 0.0, 9.0, 1.0]), torch.tensor([1.0, 0.0, 0.0, 0.0]), [2, 2])
    assert torch.isclose(alone, both)


def test_recall_counts_only_known_products():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from catalogue import mix, recall

    found = np.array([[1, 2, 3], [9, 8, 7]])
    assert recall(found, [{1, 3}, {5}], 3).tolist() == [1.0, 0.0]
    assert recall(found, [{1, 3}, {5}], 1).tolist() == [1.0, 0.0]
    assert mix([np.array([[7, 1, 2]]), np.array([[3, 1, 9]])], depth=1).tolist() == [[1]]


def test_size_rule_picks_the_smallest_that_is_close_enough():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from speed import smallest_good_enough

    score = {"student_6_layers": 0.750, "student_4_layers": 0.749, "student_2_layers": 0.746, "student_tiny": 0.744}
    assert smallest_good_enough(score) == "student_2_layers"
    assert smallest_good_enough(score | {"student_4_layers": 0.7, "student_2_layers": 0.7}) == "student_6_layers"


def test_a_step_in_pieces_gives_the_same_gradient_as_a_whole_step():
    import torch

    from train_reranker import in_pieces, list_loss

    rng = np.random.default_rng(0)
    sizes = [4, 7, 5, 6, 3, 8]
    ends = np.cumsum(sizes)
    picked = [np.arange(e - n, e) for e, n in zip(ends, sizes)]
    target = torch.tensor(rng.choice([0.01, 0.1, 1.0], ends[-1]), dtype=torch.float32)
    grads = []
    for per_pass in (0, 2):
        scores = torch.tensor(np.sin(np.arange(ends[-1])), dtype=torch.float32, requires_grad=True)
        for idx, n, share in in_pieces(picked, per_pass):
            (list_loss(scores[idx], target[idx], n) * share).backward()
        grads.append(scores.grad)
    assert torch.allclose(*grads, atol=1e-6)
