// The browser engine and the Python engine must give the same answers on the same files.
// training/expected.py writes expected.json with the Python answers.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { Tokenizer } from "@huggingface/tokenizers";
import * as ort from "onnxruntime-web/wasm";
import { Engine, Model, mix, tokens } from "../src/engine.js";

const assets = process.env.ASSETS ?? join(import.meta.dirname, "../../assets");
const json = (p) => JSON.parse(readFileSync(join(assets, p), "utf8"));
ort.env.wasm.numThreads = 1;

async function model(name, maxLen) {
  const at = (f) => join("models", name, f);
  const net = await ort.InferenceSession.create(readFileSync(join(assets, at("onnx/model_quantized.onnx"))));
  return new Model(ort, net, new Tokenizer(json(at("tokenizer.json")), json(at("tokenizer_config.json"))), maxLen);
}

test("words are cut the same way as in Python", () => {
  assert.deepEqual(tokens('20V Drill, 1/2" (2-Pack)'), ["20v", "drill", "1", "2", "2", "pack"]);
});

test("a product high on both lists comes first", () => {
  assert.deepEqual(mix([[7, 1, 2], [3, 1, 9]], 2), [1, 3]);
});

test("the browser finds what Python finds", async () => {
  const products = json("products.json");
  const vectors = new Int8Array(readFileSync(join(assets, "vectors.bin")));
  const engine = new Engine({ products, vectors, retriever: await model("retriever", 64), reranker: await model("reranker", 96) });
  const expected = json("expected.json");
  const sum = { candidates: 0, off: 0, spread: 0, top: 0 };
  for (const { query, found, score } of expected) {
    const here = await engine.scored(query);
    sum.candidates += here.found.filter((p) => found.includes(p)).length / found.length;
    const both = found.map((p, i) => [here.score.get(p), score[i]]).filter(([a]) => a !== undefined);
    const middle = both.reduce((t, [, b]) => t + b, 0) / both.length;
    sum.off += both.reduce((t, [a, b]) => t + (a - b) ** 2, 0);
    sum.spread += both.reduce((t, [, b]) => t + (b - middle) ** 2, 0);
    const top = found.map((p, i) => [p, score[i]]).sort((a, b) => b[1] - a[1]).slice(0, 10).map(([p]) => p);
    sum.top += (await engine.search(query)).filter((p) => top.includes(p)).length / 10;
  }
  const n = expected.length;
  const res = { same_candidates: sum.candidates / n, scores_explained: 1 - sum.off / sum.spread, same_top_10: sum.top / n };
  console.log(res);
  // The store has many near copies whose scores almost tie, and two computers round them differently.
  // So the scores themselves are checked, and the top 10 may swap a near copy now and then
  assert.ok(res.same_candidates >= 0.97 && res.scores_explained >= 0.99 && res.same_top_10 >= 0.9, JSON.stringify(res));
});
