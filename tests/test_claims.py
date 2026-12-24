"""Every number in the README's results table has to match the saved test report."""

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "neural.json"
README = (ROOT / "README.md").read_text(encoding="utf-8")
CLAIMS = (ROOT / "CLAIMS.md").read_text(encoding="utf-8")

ROWS = {
    "Random": "random",
    "Keyword match (BM25)": "bm25",
    "Ready made embeddings": "embed",
    "LightGBM on all signals": "lgbm",
    "My small transformer": "shipped",
    "The big one that taught it": "teacher",
}


@pytest.fixture(scope="module")
def report():
    if not REPORT.exists():
        pytest.skip("no neural results yet")
    return json.loads(REPORT.read_text(encoding="utf-8"))


def test_the_results_table_matches_the_report(report):
    table = {r["key"]: r for r in report["final"]["table"]}
    for label, key in ROWS.items():
        line = next(x for x in README.splitlines() if x.startswith("|") and label in x)
        r = table[key]
        assert f"{r['ndcg10']:.3f}" in line, label
        assert f"{r['ci_low']:.3f} to {r['ci_high']:.3f}" in line, label


def test_the_shipped_size_follows_the_written_rule(report):
    last = {k: v[-1] for k, v in report["sizes"]["practice_ndcg10"].items()}
    best = last["student_6_layers"]
    small_first = ["student_tiny", "student_2_layers", "student_4_layers", "student_6_layers"]
    assert report["sizes"]["picked"] == next(n for n in small_first if last[n] >= best - 0.005)
    assert report["final"]["student"] == report["sizes"]["picked"]


def test_every_decimal_in_the_readme_is_in_the_claims():
    text = re.sub(r"\(https?://[^)]*\)|`[^`]*`|```.*?```", " ", README, flags=re.S)
    missing = [n for n in sorted(set(re.findall(r"\d+\.\d+%?", text))) if n not in CLAIMS]
    assert not missing, missing


def test_numbers_for_other_pages():
    sys.path.insert(0, str(ROOT / "training"))
    from headline import headline

    assert json.loads((ROOT / "reports" / "headline.json").read_text(encoding="utf-8")) == headline()
