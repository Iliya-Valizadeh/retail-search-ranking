"""How small can the student get before it loses quality? Practice queries only.

The teacher's scores come from the practice run. Every student learns from the same
teacher with the same settings, so only the size changes.

Run: python training/speed.py   (writes out/speed.json)
"""

from __future__ import annotations

import json
import shutil

from common import HERE, OUT
from practice import SHORT, reranker, run

SIZES = {
    "student_4_layers": "cross-encoder/ms-marco-MiniLM-L4-v2",
    "student_2_layers": "cross-encoder/ms-marco-MiniLM-L2-v2",
    "student_tiny": "cross-encoder/ms-marco-TinyBERT-L2-v2",
}


def main() -> None:
    old = next(HERE.parent.parent.parent.joinpath("input").rglob("practice.json"), None) if not (OUT / "practice.json").exists() else OUT / "practice.json"
    picks = json.loads(old.read_text())
    teacher = OUT / picks["teacher"]
    teacher.mkdir(parents=True, exist_ok=True)
    if not (teacher / "fit_scores.npy").exists():
        shutil.copy(old.parent / picks["teacher"] / "fit_scores.npy", teacher / "fit_scores.npy")
    jobs = [reranker(n, "--base", b, "--loss", picks["loss"], *SHORT, "--teacher", picks["teacher"], "--epochs", "8")
            for n, b in SIZES.items()]
    jobs.append(reranker("student_6_layers", "--loss", picks["loss"], *SHORT, "--teacher", picks["teacher"], "--epochs", "8"))
    run(jobs)
    res = {p.parent.name: json.loads(p.read_text())["practice_ndcg10"] for p in sorted(OUT.glob("student_*/result.json"))}
    print(json.dumps(res, indent=1))
    (OUT / "speed.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
