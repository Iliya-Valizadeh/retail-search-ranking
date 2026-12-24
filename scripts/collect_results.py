"""Gather the results of the Kaggle runs into one file, reports/neural.json.

Run: python scripts/collect_results.py out/practice/out out/speed/out out/practice-full/out out/finish/out
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "practice": "practice.json",
    "practice_full": "practice_full.json",
    "sizes": "speed.json",
    "shrink": "shrink.json",
    "watch": "watch_test.json",
    "whole_store_practice": "catalogue_practice.json",
    "whole_store": "catalogue_closed_test.json",
    "final": "final_closed_test.json",
}

LEFT_OUT = ("weed", "models without cloth", "adult toy", "vape pen")


def find(name: str, folders: list[Path]) -> Path | None:
    """The newest run wins, and folders are given oldest first."""
    hits = [f / name for f in folders if (f / name).exists()]
    return hits[-1] if hits else None


def tidy(text: str) -> str:
    """Leave out searches about drugs or adult topics, and say how many."""
    head, *parts = text.split("\n## ")
    keep = [p for p in parts if not any(w in p.split("\n")[0] for w in LEFT_OUT)]
    note = (
        f"{len(parts) - len(keep)} of the 30 are about drugs or adult topics, so I left them out of this list. "
        "They still count in the score."
    )
    return "\n## ".join([head.rstrip() + "\n\n" + note + "\n", *keep])


def main(folders: list[Path]) -> None:
    res = {}
    for key, name in FILES.items():
        path = find(name, folders)
        if path is None:
            print("missing", name)
            continue
        res[key] = json.loads(path.read_text(encoding="utf-8"))
    (ROOT / "reports" / "neural.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    if (path := find("worst_closed_test.md", folders)) is not None:
        (ROOT / "reports" / "worst_searches.md").write_text(tidy(path.read_text(encoding="utf-8")), encoding="utf-8")
    print("saved", ", ".join(res))


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
