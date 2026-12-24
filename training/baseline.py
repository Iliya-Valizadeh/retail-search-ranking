"""Teach the watcher what normal searches look like, then try to fool it.

Normal means real searches whose Exact products are in the demo catalogue. Half of them
make the baseline. The other half must stay quiet. Searches from other departments and
searches in Spanish must set off the warning.

Run: python training/baseline.py   (writes out/baseline.json and out/watch_test.json)
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from common import DATA, OUT, load, rank
from engine import Engine, tokens
from watch import ALARM, Watch, make_baseline

EACH = int(os.environ.get("EACH", "300"))


def main() -> None:
    engine = Engine(OUT)
    ids = set(json.loads((OUT / "ids.json").read_text()))
    df = load(["fit", "practice"])
    hits = df[df.esci_label == "E"].groupby("query_id").product_id.apply(lambda s: len(ids & set(s)))
    text = df.groupby("query_id")["query"].first()
    rng = np.random.default_rng(rank.SEED)
    normal = rng.permutation(text[hits.index[hits >= 3]].to_numpy())
    other = rng.permutation(text[hits.index[hits == 0]].to_numpy())
    spanish = pd.read_parquet(
        DATA / "esci_examples.parquet", columns=["query"], filters=[("product_locale", "==", "es")]
    )
    groups = {
        "baseline": normal[:EACH],
        "normal": normal[EACH : 2 * EACH],
        "other_departments": other[:EACH],
        "spanish": rng.permutation(spanish["query"].unique())[:EACH],
    }

    def rows(queries) -> list[dict]:
        out = []
        for q in queries:
            if tokens(q):
                found = engine.search(q)
                out.append({"words": len(tokens(q)), "best": found["best"], "ms": found["ms"]})
        return out

    seen = {name: rows(q) for name, q in groups.items()}
    baseline = make_baseline(seen.pop("baseline"))
    (OUT / "baseline.json").write_text(json.dumps(baseline))
    res = {"alarm_above": ALARM, "normal_searches_available": len(normal)}
    for name, r in seen.items():
        watch = Watch(baseline)
        for x in r:
            watch.add(**x)
        res[name] = watch.report()
    print(json.dumps(res, indent=1), flush=True)
    (OUT / "watch_test.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
