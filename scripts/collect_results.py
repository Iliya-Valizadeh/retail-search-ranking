"""Gather the results of the Kaggle runs into one file, reports/neural.json.

Run: python scripts/collect_results.py out/practice/out out/speed/out out/practice-full/out out/finish/out
"""

from __future__ import annotations

import json
import shutil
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


def find(name: str, folders: list[Path]) -> Path | None:
    """The newest run wins, and folders are given oldest first."""
    hits = [f / name for f in folders if (f / name).exists()]
    return hits[-1] if hits else None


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
        shutil.copy(path, ROOT / "reports" / "worst_searches.md")
    print("saved", ", ".join(res))


if __name__ == "__main__":
    main([Path(p) for p in sys.argv[1:]])
