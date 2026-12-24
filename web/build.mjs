// Puts the page, the two libraries and the model files into web/dist, ready to host.
// Run: node build.mjs [folder with products.json, vectors.bin and models/]
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const assets = process.argv[2] ?? join(here, "..", "assets");
const dist = join(here, "dist");
rmSync(dist, { recursive: true, force: true });
mkdirSync(join(dist, "vendor"), { recursive: true });
cpSync(join(here, "src"), dist, { recursive: true });

const ort = join(here, "node_modules/onnxruntime-web");
for (const f of ["ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]) cpSync(join(ort, "dist", f), join(dist, "vendor", f));
const tok = join(here, "node_modules/@huggingface/tokenizers");
cpSync(join(tok, "dist/tokenizers.min.mjs"), join(dist, "vendor/tokenizers.min.mjs"));
cpSync(join(tok, "LICENSE"), join(dist, "vendor/tokenizers.LICENSE"));

for (const f of ["products.json", "vectors.bin", "models"]) cpSync(join(assets, f), join(dist, "assets", f), { recursive: true });
const size = (p) => (statSync(p).isDirectory() ? readdirSync(p).reduce((n, f) => n + size(join(p, f)), 0) : statSync(p).size);
const megabytes = size(join(dist, "assets")) / 1e6;
writeFileSync(join(dist, "assets/manifest.json"), JSON.stringify({ megabytes }));

// The table on the page is filled from the test report, so the two can never disagree
const report = join(here, "..", "reports/neural.json");
const page = join(dist, "index.html");
let rows = "";
if (existsSync(report)) {
  const { final } = JSON.parse(readFileSync(report));
  rows = final.table.map((r) => `<tr><td>${r.label}</td><td>${r.ndcg10.toFixed(3)}</td><td>${r.ci_low.toFixed(3)} to ${r.ci_high.toFixed(3)}</td></tr>`).join("\n");
}
writeFileSync(page, readFileSync(page, "utf8").replace("<!-- ROWS -->", rows).replace("<!-- MB -->", Math.ceil(size(dist) / 5e6) * 5));
console.log("web/dist is", (size(dist) / 1e6).toFixed(1), "MB");
