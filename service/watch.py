"""Notice when the searches coming in stop looking like the ones the model was tested on.

Only three numbers are kept per search: how many words it has, how sure the model was
about its best result, and how long it took. The words themselves are never stored.

The warning uses the population stability index (PSI), the usual measure for this at
banks. Below 0.10 is calm, above 0.25 means somebody should look.
"""

from __future__ import annotations

from collections import deque

import numpy as np

ALARM = 0.25
ENOUGH = 100  # fewer searches than this say nothing


def edges(values: list[float], bins: int = 5) -> list[float]:
    """Cut points that put about the same number of baseline values in each bin."""
    return sorted(set(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]).round(4).tolist()))


def shares(values: list[float], cuts: list[float]) -> np.ndarray:
    count = np.bincount(np.searchsorted(cuts, values, side="right"), minlength=len(cuts) + 1)
    return (count + 0.5) / (count.sum() + 0.5 * len(count))  # the half keeps empty bins from dividing by zero


def psi(baseline: np.ndarray, now: np.ndarray) -> float:
    return float(((now - baseline) * np.log(now / baseline)).sum())


def make_baseline(rows: list[dict]) -> dict:
    out = {}
    for name in ("words", "best"):
        values = [r[name] for r in rows]
        cuts = edges(values)
        out[name] = {"cuts": cuts, "shares": shares(values, cuts).tolist()}
    return out


class Watch:
    def __init__(self, baseline: dict, window: int = 1000):
        self.baseline = baseline
        self.rows: deque[dict] = deque(maxlen=window)

    def add(self, words: int, best: float, ms: float) -> None:
        self.rows.append({"words": words, "best": best, "ms": ms})

    def report(self) -> dict:
        rows = list(self.rows)
        out: dict = {"searches": len(rows)}
        if rows:
            ms = np.array([r["ms"] for r in rows])
            out["ms_middle"], out["ms_slowest_5_percent"] = (round(float(np.percentile(ms, p)), 1) for p in (50, 95))
        if len(rows) >= ENOUGH:
            out["psi"] = {
                n: round(psi(np.array(b["shares"]), shares([r[n] for r in rows], b["cuts"])), 3)
                for n, b in self.baseline.items()
            }
            out["look_at_this"] = max(out["psi"].values()) > ALARM
        return out
