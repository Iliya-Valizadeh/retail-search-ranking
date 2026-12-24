"""How small can the student get before it loses quality? Practice queries only.

The teacher's scores come from the practice run. Every student learns from the same
teacher with the same settings, so only the size changes.

Run: python training/speed.py   (writes out/speed.json)
"""

from __future__ import annotations

import json

from practice import OUT, SHORT, reranker, run
from train_reranker import SMALL

SIZES = {
    "student_4_layers": "cross-encoder/ms-marco-MiniLM-L4-v2",
    "student_2_layers": "cross-encoder/ms-marco-MiniLM-L2-v2",
    "student_tiny": "cross-encoder/ms-marco-TinyBERT-L2-v2",
}


ALLOWED_LOSS = 0.005


def smallest_good_enough(score: dict[str, float]) -> str:
    """The rule from docs/plan.md: the smallest student within 0.005 of the 6 layer one."""
    for name in ("student_tiny", "student_2_layers", "student_4_layers"):
        if score[name] >= score["student_6_layers"] - ALLOWED_LOSS:
            return name
    return "student_6_layers"


def main() -> None:
    picks = json.loads((OUT / "practice.json").read_text())
    how = ["--loss", picks["loss"], *SHORT, "--teacher", picks["teacher"], "--epochs", "8"]
    base = {"student_6_layers": SMALL, **SIZES}
    run([reranker(n, "--base", b, *how) for n, b in base.items()])
    score = {n: json.loads((OUT / n / "result.json").read_text())["practice_ndcg10"][-1] for n in base}
    pick = smallest_good_enough(score)
    print("picked", pick, score, flush=True)
    # Same model, two more random starts. The first one ships whatever these say
    run([reranker(f"{pick}_seed_{s}", "--base", base[pick], *how, "--seed", str(s)) for s in (8, 9)])
    res = {
        p.parent.name: json.loads(p.read_text())["practice_ndcg10"] for p in sorted(OUT.glob("student_*/result.json"))
    }
    print(json.dumps(res, indent=1))
    (OUT / "speed.json").write_text(json.dumps({"picked": pick, "practice_ndcg10": res}, indent=2))


if __name__ == "__main__":
    main()
