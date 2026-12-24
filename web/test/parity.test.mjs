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
  let same = 0;
  for (const { query, ids } of expected) {
    const found = await engine.search(query);
    same += found.filter((i) => ids.includes(i)).length / ids.length;
  }
  const share = same / expected.length;
  console.log(`top 10 agreement over ${expected.length} searches: ${(share * 100).toFixed(1)}%`);
  assert.ok(share >= 0.95, `only ${share}`);
});
