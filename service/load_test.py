"""How fast does the service answer when several people search at once?

Run: python service/load_test.py http://localhost:8000 --people 4 --searches 200 --limit-ms 1500
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SEARCHES = Path(__file__).resolve().parent.parent / "training" / "home_searches.txt"


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("url")
    a.add_argument("--people", type=int, default=4)
    a.add_argument("--searches", type=int, default=200)
    a.add_argument("--limit-ms", type=float, default=0, help="fail if the slowest 5 percent take longer")
    a.add_argument("--save", default="")
    args = a.parse_args()
    words = SEARCHES.read_text(encoding="utf-8").splitlines()

    def one(i: int) -> float:
        q = urllib.parse.urlencode({"q": words[i % len(words)]})
        start = time.perf_counter()
        with urllib.request.urlopen(f"{args.url}/search?{q}", timeout=60) as r:
            assert len(json.load(r)["results"]) == 10
        return (time.perf_counter() - start) * 1000

    res = {}
    for people in sorted({1, args.people}):
        start = time.perf_counter()
        with ThreadPoolExecutor(people) as pool:
            ms = np.array(list(pool.map(one, range(args.searches))))
        res[f"{people}_at_once"] = {
            "searches": args.searches,
            "ms_middle": round(float(np.median(ms))),
            "ms_slowest_5_percent": round(float(np.percentile(ms, 95))),
            "searches_per_second": round(args.searches / (time.perf_counter() - start), 1),
        }
    print(json.dumps(res, indent=1))
    if args.save:
        Path(args.save).write_text(json.dumps(res, indent=2))
    worst = res[f"{args.people}_at_once"]["ms_slowest_5_percent"]
    if args.limit_ms and worst > args.limit_ms:
        raise SystemExit(f"Too slow: {worst} ms, the limit is {args.limit_ms:.0f} ms")


if __name__ == "__main__":
    main()
