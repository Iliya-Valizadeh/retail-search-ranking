"""Turn a trained model into one small file that runs without PyTorch, on any processor.

ONNX is a common file format for models. Storing each weight in 8 bits instead of 32
makes the file about four times smaller. That can cost quality, so the shrunk reranker is
scored on the practice queries next to the full one before anything else uses it.

Run: python training/shrink.py --student student --retriever retriever
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from common import OUT, load, ndcg, rank

INPUTS = ["input_ids", "attention_mask", "token_type_ids"]


class Plain(torch.nn.Module):
    """Takes three tensors and gives back one, which is all an ONNX file can hold."""

    def __init__(self, model, output: str):
        super().__init__()
        self.model, self.output = model, output

    def forward(self, input_ids, attention_mask, token_type_ids):
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        return getattr(out, self.output)


def export(source: Path, target: Path, kind, output: str) -> None:
    tok = AutoTokenizer.from_pretrained(source)
    model = Plain(kind.from_pretrained(source, attn_implementation="eager").float().eval(), output)
    x = tok(
        ["cordless drill", "a longer query about paint"],
        ["drill", "paint and primer"],
        padding=True,
        return_tensors="pt",
    )
    (target / "onnx").mkdir(parents=True, exist_ok=True)
    full = target / "full.onnx"
    axes = {k: {0: "batch", 1: "tokens"} for k in INPUTS} | {output: {0: "batch"}}
    if output == "last_hidden_state":
        axes[output][1] = "tokens"
    torch.onnx.export(
        model,
        tuple(x[k] for k in INPUTS),
        str(full),
        input_names=INPUTS,
        output_names=[output],
        dynamic_axes=axes,
        opset_version=17,
        dynamo=False,
    )
    # reduce_range keeps older processors from overflowing, so scores agree between machines
    quantize_dynamic(
        full, target / "onnx" / "model_quantized.onnx", weight_type=QuantType.QInt8, per_channel=True, reduce_range=True
    )
    full.unlink()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        shutil.copy(source / name, target / name)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--student", default="student")
    a.add_argument("--retriever", default="retriever")
    a.add_argument("--limit", type=int, default=0)
    args = a.parse_args()
    models = OUT / "models"
    export(OUT / args.student, models / "reranker", AutoModelForSequenceClassification, "logits")
    export(OUT / args.retriever, models / "retriever", AutoModel, "last_hidden_state")

    from engine import Reranker

    practice = load(["practice"], args.limit)
    small = Reranker(models / "reranker").score_pairs(practice["query"].tolist(), practice["short"].tolist())
    before = ndcg(practice, np.load(OUT / args.student / "practice_scores.npy")) if not args.limit else None
    after = ndcg(practice, small)
    res = {
        "practice_ndcg10_shrunk": round(float(after.mean()), 4),
        "megabytes": {p.parent.parent.name: round(p.stat().st_size / 1e6, 1) for p in models.glob("*/onnx/*.onnx")},
    }
    if before is not None:
        res["practice_ndcg10_full"] = round(float(before.mean()), 4)
        res["shrunk_minus_full"] = rank.paired_gap(after, before)
    print(json.dumps(res, indent=1), flush=True)
    (OUT / "shrink.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
