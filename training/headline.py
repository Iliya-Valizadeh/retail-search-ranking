"""Save the few numbers my other pages show, so nobody has to type them.

Run: python training/headline.py
"""

import json
from pathlib import Path

REPORTS = Path(__file__).resolve().parent.parent / "reports"


def headline() -> dict[str, float]:
    report = json.loads((REPORTS / "neural.json").read_text(encoding="utf-8"))
    score = {r["key"]: r["ndcg10"] for r in report["final"]["table"]}
    return {
        "better_than_keywords": round(score["shipped"] / score["bm25"] - 1, 4),
        "closed_test_searches": report["final"]["queries"],
    }


if __name__ == "__main__":
    (REPORTS / "headline.json").write_text(json.dumps(headline(), indent=1) + "\n", encoding="utf-8", newline="\n")
