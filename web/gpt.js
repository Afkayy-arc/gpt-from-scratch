// The same model as src/tinygpt/model.py, run in plain JavaScript with a KV cache. No dependencies.

const PATTERN = / ?[A-Za-z]+(?:'[a-z]+)?| ?\d| ?[^\sA-Za-z\d]+|\s+(?!\S)|\s+/g;

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

export function load(buffer) {
  const view = new DataView(buffer);
  const headerLen = view.getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, headerLen)));
  const base = 4 + headerLen, w = {};
  const table = new Float32Array(65536).map((_, i) => halfToFloat(i));
  for (const t of header.tensors) {
    const n = t.shape.reduce((a, b) => a * b, 1);
    const half = new Uint16Array(buffer, base + t.offset, n);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = table[half[i]];
    w[t.name] = out;
  }
  return new GPT(header.config, w, new Tokenizer(header.merges));
}

export class Tokenizer {
  constructor(merges) {
    this.ranks = new Map(merges.map(([a, b], i) => [a * 65536 + b, i]));
    this.vocab = Array.from({ length: 256 }, (_, i) => new Uint8Array([i]));
    for (const [a, b] of merges) this.vocab.push(new Uint8Array([...this.vocab[a], ...this.vocab[b]]));
    this.eot = this.vocab.length;
  }

  encode(text) {
    const out = [];
    for (const word of text.match(PATTERN) ?? []) {
      let ids = [...new TextEncoder().encode(word)];
      while (ids.length > 1) {
        let best = -1, rank = Infinity;
        for (let i = 0; i < ids.length - 1; i++) {
          const r = this.ranks.get(ids[i] * 65536 + ids[i + 1]);
          if (r !== undefined && r < rank) { rank = r; best = i; }
        }
        if (best < 0) break;
        const [a, b] = [ids[best], ids[best + 1]], merged = [];
        for (let i = 0; i < ids.length; i++) {
          if (i < ids.length - 1 && ids[i] === a && ids[i + 1] === b) { merged.push(256 + rank); i++; }
          else merged.push(ids[i]);
        }
        ids = merged;
      }
      out.push(...ids);
    }
    return out;
  }

  bytes(id) { return id === this.eot ? new Uint8Array() : this.vocab[id]; }
}

function matvec(W, x, rows, cols, out) {  // out = W x, W stored (rows, cols) like nn.Linear
  for (let r = 0; r < rows; r++) {
    let s = 0;
    const o = r * cols;
    for (let c = 0; c < cols; c++) s += W[o + c] * x[c];
    out[r] = s;
  }
  return out;
}

function rmsnorm(x, g, out) {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
  const k = 1 / Math.sqrt(ss / x.length + 1e-5);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * k * g[i];
  return out;
}

const gelu = (x) => 0.5 * x * (1 + Math.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));

export class GPT {
  constructor(config, weights, tokenizer) {
    Object.assign(this, { config, w: weights, tokenizer });
    const d = config.dim;
    this.buf = { x: new Float32Array(d), h: new Float32Array(d), qkv: new Float32Array(3 * d),
      att: new Float32Array(d), mlp: new Float32Array(4 * d), logits: new Float32Array(config.vocab),
      scores: new Float32Array(config.context) };
    this.reset();
  }

  reset() {
    const { layers, context, dim } = this.config;
    this.keys = Array.from({ length: layers }, () => new Float32Array(context * dim));
    this.values = Array.from({ length: layers }, () => new Float32Array(context * dim));
    this.pos = 0;
  }

  // Feed one token, get logits for the next one.
  step(token) {
    const { dim: d, heads, layers, vocab } = this.config, hd = d / heads, w = this.w, b = this.buf;
    const t = this.pos++;
    for (let i = 0; i < d; i++) b.x[i] = w["tok.weight"][token * d + i] + w["pos.weight"][t * d + i];
    for (let l = 0; l < layers; l++) {
      const p = `blocks.${l}.`;
      matvec(w[p + "qkv.weight"], rmsnorm(b.x, w[p + "norm1.weight"], b.h), 3 * d, d, b.qkv);
      this.keys[l].set(b.qkv.subarray(d, 2 * d), t * d);
      this.values[l].set(b.qkv.subarray(2 * d, 3 * d), t * d);
      for (let hh = 0; hh < heads; hh++) {
        const o = hh * hd;
        let max = -Infinity;
        for (let j = 0; j <= t; j++) {
          let s = 0;
          for (let i = 0; i < hd; i++) s += b.qkv[o + i] * this.keys[l][j * d + o + i];
          b.scores[j] = s / Math.sqrt(hd);
          if (b.scores[j] > max) max = b.scores[j];
        }
        let sum = 0;
        for (let j = 0; j <= t; j++) { b.scores[j] = Math.exp(b.scores[j] - max); sum += b.scores[j]; }
        for (let i = 0; i < hd; i++) {
          let s = 0;
          for (let j = 0; j <= t; j++) s += b.scores[j] * this.values[l][j * d + o + i];
          b.att[o + i] = s / sum;
        }
      }
      matvec(w[p + "proj.weight"], b.att, d, d, b.h);
      for (let i = 0; i < d; i++) b.x[i] += b.h[i];
      matvec(w[p + "up.weight"], rmsnorm(b.x, w[p + "norm2.weight"], b.h), 4 * d, d, b.mlp);
      for (let i = 0; i < 4 * d; i++) b.mlp[i] = gelu(b.mlp[i]);
      matvec(w[p + "down.weight"], b.mlp, d, 4 * d, b.h);
      for (let i = 0; i < d; i++) b.x[i] += b.h[i];
    }
    return matvec(w["tok.weight"], rmsnorm(b.x, w["norm.weight"], b.h), vocab, d, b.logits);
  }

  static sample(logits, temperature = 0.8, topK = 40, random = Math.random) {
    const idx = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, topK);
    const t = Math.max(temperature, 1e-5), top = logits[idx[0]];
    const p = idx.map((i) => Math.exp((logits[i] - top) / t));
    let r = random() * p.reduce((a, b) => a + b, 0);
    for (let k = 0; k < idx.length; k++) if ((r -= p[k]) <= 0) return idx[k];
    return idx[idx.length - 1];
  }

  // Yields decoded text pieces as they are generated.
  *generate(prompt, { tokens = 250, temperature = 0.8, topK = 40, random = Math.random } = {}) {
    this.reset();
    const ids = [this.tokenizer.eot, ...this.tokenizer.encode(prompt)];
    const decoder = new TextDecoder();
    let logits;
    for (const id of ids) logits = this.step(id);
    for (let n = 0; n < tokens && this.pos < this.config.context; n++) {
      const next = GPT.sample(logits, temperature, topK, random);
      if (next === this.tokenizer.eot) break;
      yield decoder.decode(this.tokenizer.bytes(next), { stream: true });
      logits = this.step(next);
    }
  }
}
