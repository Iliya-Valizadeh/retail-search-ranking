"""Train a transformer that reads a query and a product together and scores the match.

Two ways to learn from the four labels:
  mse    push each score toward its gain (Exact 1.0, Substitute 0.1, Complement 0.01, Irrelevant 0)
  list   look at all products of one query together and push the best ones to the top

With --teacher the model also copies the scores of a bigger model (distillation).

Run: python training/train_reranker.py --name small_list --loss list
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import DEVICE, MAX_PRODUCTS, OUT, Pairs, load, ndcg, predict, rank

SMALL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def to_grid(values: torch.Tensor, sizes: list[int], fill: float) -> torch.Tensor:
    """One row per query, one column per product. Empty places get the fill value."""
    return torch.nn.utils.rnn.pad_sequence(torch.split(values, sizes), batch_first=True, padding_value=fill)


def list_loss(scores: torch.Tensor, target: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    """Cross entropy between the model's share of attention per product and the wanted share."""
    log_share = F.log_softmax(to_grid(scores, sizes, -1e4), dim=1)
    wanted = to_grid(target, sizes, 0.0)
    total = wanted.sum(dim=1, keepdim=True)
    keep = total[:, 0] > 0  # a query with no relevant product teaches nothing here
    return -((wanted / total.clamp(min=1e-9)) * log_share).sum(dim=1)[keep].mean()


def teacher_loss(scores: torch.Tensor, teacher: torch.Tensor, sizes: list[int]) -> torch.Tensor:
    """Same idea, with the bigger model's scores as the wanted order."""
    wanted = F.softmax(to_grid(teacher, sizes, -1e4), dim=1)
    return -(wanted * F.log_softmax(to_grid(scores, sizes, -1e4), dim=1)).sum(dim=1).mean()


def in_pieces(picked: list[np.ndarray], per_pass: int) -> list[tuple[np.ndarray, list[int], float]]:
    """Cut one training step into smaller ones that fit in memory: pairs, pairs per query, share of the step.

    The gradients add up to the same step, so this changes the memory and not the training.
    """
    per_pass = per_pass or len(picked)
    chunks = [picked[i : i + per_pass] for i in range(0, len(picked), per_pass)]
    return [(np.concatenate(c), [len(g) for g in c], len(c) / len(picked)) for c in chunks]


def sample_queries(groups: list[np.ndarray], rng: np.random.Generator) -> list[np.ndarray]:
    return [g if len(g) <= MAX_PRODUCTS else rng.choice(g, MAX_PRODUCTS, replace=False) for g in groups]


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--name", required=True)
    a.add_argument("--base", default=SMALL)
    a.add_argument("--loss", choices=["mse", "list"], default="list")
    a.add_argument("--text", choices=["short", "full"], default="short")
    a.add_argument("--max-len", type=int, default=96)
    a.add_argument("--epochs", type=int, default=4)
    a.add_argument("--lr", type=float, default=5e-5)
    a.add_argument("--queries-per-step", type=int, default=32)
    a.add_argument("--queries-per-pass", type=int, default=0, help="fewer at once when memory is short")
    a.add_argument("--teacher", default="", help="name of a finished run whose fit scores are copied")
    a.add_argument("--save-fit-scores", action="store_true", help="score the training pairs, for a student")
    a.add_argument("--seed", type=int, default=rank.SEED)
    a.add_argument("--limit", type=int, default=0, help="few queries only, to test the code")
    args = a.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    df = load(["fit", "practice"], args.limit)
    fit, practice = (df[df.role == r].reset_index(drop=True) for r in ("fit", "practice"))
    tok = AutoTokenizer.from_pretrained(args.base)
    # .float() because some checkpoints are stored in half precision and cannot be trained that way
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=1).float().to(DEVICE)
    fit_data = Pairs(fit, tok, args.text, args.max_len)
    practice_data = Pairs(practice, tok, args.text, args.max_len)
    gain = torch.tensor(fit.gain.to_numpy(), dtype=torch.float32, device=DEVICE)
    teacher = None
    if args.teacher:
        teacher = torch.tensor(np.load(OUT / args.teacher / "fit_scores.npy"), device=DEVICE)
    groups = [np.asarray(g) for g in fit.groupby("query_id").indices.values()]

    steps = args.epochs * int(np.ceil(len(groups) / args.queries_per_step))
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}], lr=args.lr
    )
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm + 1)))
    )
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")

    start = time.time()
    scores = predict(model, practice_data)
    res = {
        "args": vars(args),
        "fit_queries": len(groups),
        "practice_queries": int(practice.query_id.nunique()),
        "practice_ndcg10": [round(float(ndcg(practice, scores).mean()), 4)],
        "loss": [],
    }
    print(args.name, "before training", res["practice_ndcg10"], flush=True)
    for epoch in range(args.epochs):
        model.train()
        order, seen = rng.permutation(len(groups)), []
        for i in range(0, len(order), args.queries_per_step):
            picked = sample_queries([groups[j] for j in order[i : i + args.queries_per_step]], rng)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for idx, sizes, share in in_pieces(picked, args.queries_per_pass):
                with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
                    logits = model(**fit_data.batch(idx)).logits[:, 0]
                logits = logits.float()
                if args.loss == "mse":
                    loss = F.mse_loss(torch.sigmoid(logits), gain[idx])
                else:
                    loss = list_loss(logits, gain[idx], sizes)
                if teacher is not None:
                    loss = 0.5 * loss + 0.5 * teacher_loss(logits, teacher[idx], sizes)
                scaler.scale(loss * share).backward()
                step_loss += loss.item() * share
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            seen.append(step_loss)
        scores = predict(model, practice_data)
        res["practice_ndcg10"].append(round(float(ndcg(practice, scores).mean()), 4))
        res["loss"].append(round(float(np.mean(seen)), 4))
        print(
            args.name,
            "epoch",
            epoch + 1,
            res["loss"][-1],
            res["practice_ndcg10"][-1],
            f"{(time.time() - start) / 60:.1f} min",
            flush=True,
        )

    res["minutes"] = round((time.time() - start) / 60, 1)
    np.save(out / "practice_scores.npy", scores)
    if args.save_fit_scores:
        np.save(out / "fit_scores.npy", predict(model, fit_data))
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "result.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
