"""All practice runs in order, two at a time on two GPUs. The closed test is never loaded.

  Round 1  small model: which loss, and does the product's bullet text help?
  Round 2  two bigger models with the winner of round 1. The better one becomes the teacher
  Round 3  small model that copies the teacher, and the retriever
  Round 4  search all 1.2 million products

Run: python training/practice.py   (writes out/practice.json)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("RUN_OUT", HERE / "out"))
SHORT, FULL = ["--text", "short", "--max-len", "96"], ["--text", "full", "--max-len", "256"]
BIG = ["--epochs", "2", "--lr", "2e-5", "--queries-per-step", "4", "--save-fit-scores"]
EXTRA = os.environ.get("EXTRA_ARGS", "").split()


def run(jobs: list[list[str]]) -> None:
    """Start the next job as soon as a GPU is free. A failed job is reported, not hidden."""
    free, busy = list(range(max(1, torch.cuda.device_count()))), {}
    todo = list(jobs)
    while todo or busy:
        while todo and free:
            gpu, job = free.pop(0), todo.pop(0)
            print("start", " ".join(job), "on GPU", gpu, flush=True)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "TOKENIZERS_PARALLELISM": "true"}
            busy[subprocess.Popen([sys.executable, *job], cwd=HERE, env=env)] = (gpu, job)
        time.sleep(2)
        for p in [p for p in busy if p.poll() is not None]:
            gpu, job = busy.pop(p)
            free.append(gpu)
            if p.returncode:
                print("FAILED", " ".join(job), "code", p.returncode, flush=True)


def reranker(name: str, *args: str) -> list[str]:
    return ["train_reranker.py", "--name", name, *args, *EXTRA]


def last(name: str) -> float:
    f = OUT / name / "result.json"
    return json.loads(f.read_text())["practice_ndcg10"][-1] if f.exists() else -1.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    texts = {"short": SHORT, "full": FULL}
    run(
        [
            reranker(f"small_{loss}_{t}", "--loss", loss, *texts[t])
            for t in ("full", "short")
            for loss in ("mse", "list")
        ]
    )
    loss = max(("mse", "list"), key=lambda x: last(f"small_{x}_short") + last(f"small_{x}_full"))
    text = max(("short", "full"), key=lambda t: last(f"small_{loss}_{t}"))
    print("round 1 picks", loss, text, flush=True)

    bases = {"big_deberta": "microsoft/deberta-v3-base", "big_electra": "cross-encoder/ms-marco-electra-base"}
    run([reranker(n, "--base", b, "--loss", loss, *texts[text], *BIG) for n, b in bases.items()])
    teacher = max(bases, key=last)
    print("round 2 picks", teacher, last(teacher), flush=True)

    run(
        [
            reranker("student", "--loss", loss, *SHORT, "--teacher", teacher),
            ["train_retriever.py", *EXTRA],
        ]
    )
    run([["catalogue.py"]] if not EXTRA else [])
    summary = {
        "loss": loss,
        "text": text,
        "teacher": teacher,
        "runs": {p.parent.name: json.loads(p.read_text()) for p in sorted(OUT.glob("*/result.json"))},
    }
    (OUT / "practice.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v["practice_ndcg10"] for k, v in summary["runs"].items()}, indent=1))


if __name__ == "__main__":
    main()
