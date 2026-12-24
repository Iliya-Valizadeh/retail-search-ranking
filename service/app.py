"""The search engine as a small web service.

  GET /search?q=cordless+drill   the 10 best products
  GET /similar/42                products like number 42
  GET /health                    is it up, and which model is it running
  GET /metrics                   speed, and whether searches have changed. No search text is kept

Run: uvicorn app:app --app-dir service
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request

from engine import Engine, tokens
from watch import Watch

ASSETS = Path(os.environ.get("ASSETS", Path(__file__).resolve().parent.parent / "assets"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.engine = Engine(ASSETS, threads=int(os.environ.get("THREADS", "2")))
    app.state.watch = Watch(json.loads((ASSETS / "baseline.json").read_text()))
    app.state.engine.search("warm up")
    yield


app = FastAPI(title="Home improvement search", version="1.0.0", lifespan=lifespan)


def card(engine: Engine, i: int) -> dict:
    title, brand = engine.products[i]
    return {"id": i, "title": title, "brand": brand}


@app.get("/search")
def search(request: Request, q: str = Query(min_length=1, max_length=120), k: int = Query(10, ge=1, le=20)) -> dict:
    engine: Engine = request.app.state.engine
    if not tokens(q):
        raise HTTPException(422, "The search needs at least one letter or number.")
    found = engine.search(q, k)
    request.app.state.watch.add(len(tokens(q)), found["best"], found["ms"])
    return {"ms": found["ms"], "results": [card(engine, i) for i in found["ids"]]}


@app.get("/similar/{item}")
def similar(request: Request, item: int) -> dict:
    engine: Engine = request.app.state.engine
    if not 0 <= item < len(engine.products):
        raise HTTPException(404, "No product has this number.")
    return {"of": card(engine, item), "results": [card(engine, i) for i in engine.similar(item)]}


@app.get("/health")
def health(request: Request) -> dict:
    return {"ok": True, "products": len(request.app.state.engine.products), "version": app.version}


@app.get("/metrics")
def metrics(request: Request) -> dict:
    return request.app.state.watch.report()
