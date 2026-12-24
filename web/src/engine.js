// The search engine in the browser. Same four steps as service/engine.py:
// keywords, meaning, mix, rerank. test/parity.test.mjs checks that both agree.

const K1 = 1.5;
const B = 0.75;
export const CANDIDATES = 50;
export const RERANK = 32;

export const tokens = (text) => text.toLowerCase().match(/[a-z0-9]+/g) ?? [];

/** BM25: rare words count more, repeats count a little more, long titles count less. */
export class Keywords {
  constructor(titles) {
    this.index = new Map();
    const length = titles.map((t, i) => {
      const words = tokens(t);
      const count = new Map();
      for (const w of words) count.set(w, (count.get(w) ?? 0) + 1);
      for (const [w, n] of count) {
        if (!this.index.has(w)) this.index.set(w, []);
        this.index.get(w).push([i, n]);
      }
      return words.length;
    });
    this.n = titles.length;
    const mean = Math.max(length.reduce((a, b) => a + b, 0) / this.n, 1);
    this.penalty = length.map((x) => K1 * (1 - B + (B * x) / mean));
  }

  search(query, k) {
    const score = new Map();
    for (const w of new Set(tokens(query))) {
      const hits = this.index.get(w) ?? [];
      const idf = Math.log(1 + (this.n - hits.length + 0.5) / (hits.length + 0.5));
      for (const [i, n] of hits) {
        score.set(i, (score.get(i) ?? 0) + (idf * n * (K1 + 1)) / (n + this.penalty[i]));
      }
    }
    return topOf(score, k);
  }
}

const topOf = (score, k) => [...score].sort((a, b) => b[1] - a[1] || a[0] - b[0]).slice(0, k).map((x) => x[0]);

/** Reciprocal rank fusion: each list gives a product 1 / (60 + its place). */
export function mix(lists, k) {
  const points = new Map();
  for (const row of lists) row.forEach((i, at) => points.set(i, (points.get(i) ?? 0) + 1 / (61 + at)));
  return topOf(points, k);
}

/** A shrunk transformer and its tokenizer. `ort` is onnxruntime-web. */
export class Model {
  constructor(ort, session, tokenizer, maxLen) {
    Object.assign(this, { ort, session, tokenizer, maxLen });
    [this.cls, this.sep] = ["[CLS]", "[SEP]"].map((t) => tokenizer.token_to_id(t));
  }

  /** Each row is one text, or a [query, product] pair. The product is cut if it is too long. */
  async run(rows) {
    const plain = (t) => this.tokenizer.encode(t, { add_special_tokens: false }).ids;
    const built = rows.map((row) => {
      if (typeof row === "string") return { ids: [this.cls, ...plain(row).slice(0, this.maxLen - 2), this.sep], first: Infinity };
      const q = plain(row[0]).slice(0, this.maxLen - 4);
      const p = plain(row[1]).slice(0, this.maxLen - q.length - 3);
      return { ids: [this.cls, ...q, this.sep, ...p, this.sep], first: q.length + 2 };
    });
    const width = Math.max(...built.map((r) => r.ids.length));
    const size = built.length * width;
    const [ids, mask, type] = [0, 1, 2].map(() => new BigInt64Array(size));
    built.forEach((r, i) => r.ids.forEach((id, j) => {
      ids[i * width + j] = BigInt(id);
      mask[i * width + j] = 1n;
      type[i * width + j] = j >= r.first ? 1n : 0n;
    }));
    const tensor = (x) => new this.ort.Tensor("int64", x, [built.length, width]);
    const out = await this.session.run({ input_ids: tensor(ids), attention_mask: tensor(mask), token_type_ids: tensor(type) });
    return { data: Object.values(out)[0].data, width, lengths: built.map((r) => r.ids.length) };
  }
}

export class Engine {
  constructor({ products, vectors, retriever, reranker }) {
    this.products = products;
    this.titles = products.map(([title, brand]) => `${title} | ${brand}`);
    this.vectors = vectors;
    this.dims = vectors.length / products.length;
    this.size = products.map((_, i) => Math.hypot(...vectors.subarray(i * this.dims, (i + 1) * this.dims)));
    this.keywords = new Keywords(this.titles);
    this.retriever = retriever;
    this.reranker = reranker;
  }

  /** Average the word vectors of the query and scale the result to length one. */
  async embed(query) {
    const { data, width } = await this.retriever.run([query]);
    const v = new Float32Array(this.dims);
    for (let t = 0; t < width; t++) for (let d = 0; d < this.dims; d++) v[d] += data[t * this.dims + d] / width;
    const size = Math.hypot(...v);
    return v.map((x) => x / size);
  }

  nearest(vector, k) {
    const { vectors, dims } = this;
    const score = new Map();
    for (let i = 0, at = 0; i < this.products.length; i++) {
      let s = 0;
      for (let d = 0; d < dims; d++) s += vectors[at++] * vector[d];
      score.set(i, s / this.size[i]);
    }
    return topOf(score, k);
  }

  /** The products both lists agree on most, and what the ranker thinks of each. */
  async scored(query) {
    const words = this.keywords.search(query, CANDIDATES);
    const meaning = this.nearest(await this.embed(query), CANDIDATES);
    const found = mix([words, meaning], RERANK);
    const score = new Map();
    // Titles of similar length go together, so short ones are not slowed by long ones
    const order = [...found].sort((a, b) => this.titles[a].length - this.titles[b].length);
    for (let i = 0; i < order.length; i += 16) {
      const part = order.slice(i, i + 16);
      const { data } = await this.reranker.run(part.map((p) => [query, this.titles[p]]));
      part.forEach((p, j) => score.set(p, data[j]));
    }
    return { found, score };
  }

  async search(query, k = 10) {
    const { found, score } = await this.scored(query);
    const place = new Map(found.map((p, at) => [p, at]));
    return [...found].sort((a, b) => score.get(b) - score.get(a) || place.get(a) - place.get(b)).slice(0, k);
  }

  similar(i, k = 6) {
    const v = this.vectors.subarray(i * this.dims, (i + 1) * this.dims);
    return this.nearest(v, k + 1).filter((j) => j !== i).slice(0, k);
  }
}
