"""Train the model that finds candidates: queries and products become vectors in one space.

Each step takes many queries, one Exact product for each, and one product people marked
as not Exact. A query must land closer to its own Exact product than to all the others.

Run: python training/train_retriever.py --name retriever
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from common import DEVICE, OUT, load, ndcg, rank

BASE = "sentence-transformers/all-MiniLM-L6-v2"
MAX_LEN = 64
SCALE = 20.0


def embed(model, tok, texts: list[str]) -> torch.Tensor:
    """Average the word vectors and scale to length one, so a dot product is the cosine."""
    enc = tok(texts, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
    with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        words = model(**enc).last_hidden_state.float()
    mask = enc["attention_mask"].unsqueeze(-1)
    return F.normalize((words * mask).sum(1) / mask.sum(1), dim=1)


@torch.no_grad()
def embed_all(model, tok, texts: list[str], batch_size: int = 1024, park: bool = False) -> torch.Tensor:
    """One vector per text. park keeps them in normal memory at half size, for a list too big for the GPU."""
    model.eval()
    order = np.argsort([-len(t) for t in texts])
    parts = []
    for i in range(0, len(order), batch_size):
        part = embed(model, tok, [texts[j] for j in order[i : i + batch_size]])
        parts.append(part.half().cpu() if park else part)
    out = torch.cat(parts)
    back = torch.empty_like(out)
    back[torch.tensor(order, device=out.device)] = out
    return back


def score_pairs(model, tok, df) -> np.ndarray:
    q_row, qs = df["query"].factorize()
    p_row, ps = df["short"].factorize()
    q, p = embed_all(model, tok, list(qs)), embed_all(model, tok, list(ps))
    return (q[q_row] * p[p_row]).sum(1).cpu().numpy()


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--name", default="retriever")
    a.add_argument("--epochs", type=int, default=30)
    a.add_argument("--batch", type=int, default=256)
    a.add_argument("--lr", type=float, default=5e-5)
    a.add_argument("--seed", type=int, default=rank.SEED)
    a.add_argument("--limit", type=int, default=0)
    args = a.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = OUT / args.name
    out.mkdir(parents=True, exist_ok=True)
    df = load(["fit", "practice"], args.limit)
    fit, practice = (df[df.role == r].reset_index(drop=True) for r in ("fit", "practice"))
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModel.from_pretrained(BASE).float().to(DEVICE)

    texts = fit.short.to_numpy()
    query = fit.groupby("query_id")["query"].first()
    good = fit[fit.esci_label == "E"].groupby("query_id").indices
    good = {k: fit.index[fit.esci_label == "E"].to_numpy()[v] for k, v in good.items()}
    bad = fit[fit.esci_label != "E"].groupby("query_id").indices
    bad = {k: fit.index[fit.esci_label != "E"].to_numpy()[v] for k, v in bad.items()}
    ids = np.array([i for i in good if i in bad])

    steps = args.epochs * int(np.ceil(len(ids) / args.batch))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / (steps - warm + 1)))
    )
    scaler = torch.amp.GradScaler(DEVICE, enabled=DEVICE == "cuda")
    start = time.time()
    res = {
        "args": vars(args),
        "practice_ndcg10": [round(float(ndcg(practice, score_pairs(model, tok, practice)).mean()), 4)],
    }
    print("retriever before training", res["practice_ndcg10"], flush=True)
    for epoch in range(args.epochs):
        model.train()
        for part in np.array_split(rng.permutation(ids), int(np.ceil(len(ids) / args.batch))):
            q = embed(model, tok, [query[i] for i in part])
            pos = embed(model, tok, [texts[rng.choice(good[i])] for i in part])
            neg = embed(model, tok, [texts[rng.choice(bad[i])] for i in part])
            loss = F.cross_entropy(SCALE * q @ torch.cat([pos, neg]).T, torch.arange(len(part), device=DEVICE))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        if (epoch + 1) % 5 == 0 or epoch + 1 == args.epochs:
            res["practice_ndcg10"].append(round(float(ndcg(practice, score_pairs(model, tok, practice)).mean()), 4))
            print(
                "retriever epoch",
                epoch + 1,
                round(loss.item(), 4),
                res["practice_ndcg10"][-1],
                f"{(time.time() - start) / 60:.1f} min",
                flush=True,
            )
    res["minutes"] = round((time.time() - start) / 60, 1)
    np.save(out / "practice_scores.npy", score_pairs(model, tok, practice))
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "result.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
