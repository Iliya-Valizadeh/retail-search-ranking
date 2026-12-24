"""Save what the Python engine finds and scores for 20 searches, so the browser engine can be checked.

Run: python training/expected.py assets
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from common import HERE
from engine import Engine

if __name__ == "__main__":
    assets = Path(sys.argv[1])
    searches = (HERE / "home_searches.txt").read_text(encoding="utf-8").splitlines()[::15][:14]
    searches += [
        "something to stop a draft under my door",
        "drill without battery",
        "quiet fan for bathroom",
        "hang a heavy picture on drywall",
        '1/2" copper pipe',
        "ladder 6 ft not aluminum",
    ]
    engine = Engine(assets)
    rows = []
    for q in searches:
        found, score = engine.scored(q)
        rows.append({"query": q, "found": found, "score": [round(float(s), 5) for s in score]})
    (assets / "expected.json").write_text(json.dumps(rows), encoding="utf-8")
    print(len(rows), "searches saved")
