// Runs the models away from the page, so typing and scrolling never freeze.
import * as ort from "./vendor/ort.wasm.min.mjs";
import { Tokenizer } from "./vendor/tokenizers.min.mjs";
import { Engine, Keywords, Model } from "./engine.js";

ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.wasm.numThreads = 1;

let engine;
let keywords;
let titles;

async function get(path, how, onBytes) {
  const res = await fetch(new URL(path, import.meta.url));
  if (!res.ok) throw new Error(`${path} did not load (${res.status})`);
  const parts = [];
  const reader = res.body.getReader();
  for (let chunk = await reader.read(); !chunk.done; chunk = await reader.read()) {
    parts.push(chunk.value);
    onBytes?.(chunk.value.length);
  }
  const blob = new Blob(parts);
  return how === "json" ? JSON.parse(await blob.text()) : blob.arrayBuffer();
}

async function load() {
  const { megabytes } = await get("./assets/manifest.json", "json");
  let bytes = 0;
  const seen = (n) => {
    bytes += n;
    postMessage({ type: "progress", share: Math.min(bytes / 1e6 / megabytes, 1) });
  };
  const products = await get("./assets/products.json", "json", seen);
  titles = products.map(([t, b]) => `${t} | ${b}`);
  keywords = new Keywords(titles);
  postMessage({ type: "keywords-ready", count: products.length });
  const model = async (name, maxLen) => {
    const [net, tok, cfg] = await Promise.all([
      get(`./assets/models/${name}/onnx/model_quantized.onnx`, "bytes", seen),
      get(`./assets/models/${name}/tokenizer.json`, "json", seen),
      get(`./assets/models/${name}/tokenizer_config.json`, "json"),
    ]);
    return new Model(ort, await ort.InferenceSession.create(net), new Tokenizer(tok, cfg), maxLen);
  };
  const [vectors, retriever, reranker] = await Promise.all([
    get("./assets/vectors.bin", "bytes", seen), model("retriever", 64), model("reranker", 96)]);
  engine = new Engine({ products, vectors: new Int8Array(vectors), retriever, reranker });
  await engine.search("warm up");
  postMessage({ type: "ready" });
}

const card = (i) => ({ id: i, title: titles[i].slice(0, titles[i].lastIndexOf(" | ")), brand: titles[i].slice(titles[i].lastIndexOf(" | ") + 3) });

onmessage = async ({ data }) => {
  try {
    if (data.type === "similar") {
      postMessage({ type: "similar", of: card(data.id), items: engine.similar(data.id).map(card) });
      return;
    }
    if (!keywords) return; // the page asks again once the products are here
    postMessage({ type: "keyword-results", turn: data.turn, items: keywords.search(data.query, 10).map(card) });
    if (!engine) return;
    const start = performance.now();
    const items = (await engine.search(data.query)).map(card);
    postMessage({ type: "results", turn: data.turn, items, ms: performance.now() - start });
  } catch (error) {
    postMessage({ type: "error", message: String(error.message ?? error) });
  }
};

load().catch((error) => postMessage({ type: "error", message: String(error.message ?? error) }));
