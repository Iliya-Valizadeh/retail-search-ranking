"""The parts of the practice run that ran out of memory the first time, now in smaller pieces.

  Round 1  the same small model with the product's bullet text
  Round 4  search all 1.2 million products

Run: python training/practice_full.py   (writes out/practice_full.json)
"""

from __future__ import annotations

import json

from practice import FULL, OUT, last, reranker, run


def main() -> None:
    pieces = ["--queries-per-pass", "8"]
    run([reranker(f"small_{loss}_full", "--loss", loss, *FULL, *pieces) for loss in ("list", "mse")])
    run([["catalogue.py"]])
    names = [f"small_{loss}_{text}" for loss in ("list", "mse") for text in ("short", "full")]
    scores = {n: last(n) for n in names}
    (OUT / "practice_full.json").write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=1))


if __name__ == "__main__":
    main()
