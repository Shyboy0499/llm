// tinygpt.js: the same model as tinygpt/model.py, rewritten in plain
// JavaScript so a web page (or node) can run the trained weights with no
// libraries and no internet. It processes one character at a time and keeps
// each layer's keys and values (a "KV cache"), which is also how real LLMs
// generate text quickly.
(function (root) {
  "use strict";

  // Weights are shipped as 16-bit floats to halve the file size.
  function halfTable() {
    const t = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
      t[h] = e === 0 ? s * f * 2 ** -24 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * 2 ** (e - 15);
    }
    return t;
  }

  function decodeWeights(pack) {
    const bin = atob(pack.data);
    const half = new Uint16Array(bin.length / 2);
    for (let i = 0; i < half.length; i++) half[i] = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
    const table = halfTable(), W = {};
    for (const [name, [offset, size, ...shape]] of Object.entries(pack.index)) {
      const a = new Float32Array(size);
      for (let i = 0; i < size; i++) a[i] = table[half[offset + i]];
      a.shape = shape;
      W[name] = a;
    }
    return W;
  }

  // y = W x + b, with W stored like PyTorch's nn.Linear: [out, in]
  function linear(x, w, b, nOut) {
    const nIn = x.length, y = new Float32Array(nOut);
    for (let o = 0; o < nOut; o++) {
      let s = b ? b[o] : 0;
      const row = o * nIn;
      for (let i = 0; i < nIn; i++) s += w[row + i] * x[i];
      y[o] = s;
    }
    return y;
  }

  function layerNorm(x, g, b) {
    const n = x.length;
    let mean = 0;
    for (let i = 0; i < n; i++) mean += x[i];
    mean /= n;
    let v = 0;
    for (let i = 0; i < n; i++) v += (x[i] - mean) ** 2;
    const inv = 1 / Math.sqrt(v / n + 1e-5), y = new Float32Array(n);
    for (let i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * g[i] + b[i];
    return y;
  }

  function erf(x) { // Abramowitz & Stegun 7.1.26, error < 1.5e-7
    const s = x < 0 ? -1 : 1, a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
    const y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
    return s * y;
  }
  const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

  function softmax(logits, temperature = 1) {
    const T = Math.max(temperature, 1e-6), p = new Float32Array(logits.length);
    let max = -Infinity, sum = 0;
    for (const v of logits) max = Math.max(max, v / T);
    for (let i = 0; i < p.length; i++) { p[i] = Math.exp(logits[i] / T - max); sum += p[i]; }
    for (let i = 0; i < p.length; i++) p[i] /= sum;
    return p;
  }

  class TinyGPT {
    constructor(model) {
      this.cfg = model.config;
      this.chars = model.chars;
      this.stoi = new Map(this.chars.map((c, i) => [c, i]));
      this.W = decodeWeights(model.weights);
      this.reset();
    }

    reset() {
      const { n_layer, block_size, n_embd } = this.cfg;
      this.K = Array.from({ length: n_layer }, () => new Float32Array(block_size * n_embd));
      this.V = Array.from({ length: n_layer }, () => new Float32Array(block_size * n_embd));
      this.t = 0;
    }

    encode(text) { return [...text].filter((c) => this.stoi.has(c)).map((c) => this.stoi.get(c)); }
    decode(ids) { return ids.map((i) => this.chars[i]).join(""); }

    // Feed one token; returns the next-token logits and this token's attention
    // rows: attn[layer][head] = weights over positions 0..t
    step(id) {
      const { n_layer: L, n_head: H, n_embd: C, block_size, vocab_size } = this.cfg;
      const W = this.W, t = this.t, D = C / H, scale = 1 / Math.sqrt(D);
      if (t >= block_size) throw new Error("context full: call reset()");
      const x = new Float32Array(C);
      const te = W["tok_emb.weight"], pe = W["pos_emb.weight"];
      for (let i = 0; i < C; i++) x[i] = te[id * C + i] + pe[t * C + i];   // token + position
      const attn = [];
      for (let l = 0; l < L; l++) {
        const p = `blocks.${l}.`;
        // --- attention: this token's query against every earlier key ---
        const h = layerNorm(x, W[p + "ln1.weight"], W[p + "ln1.bias"]);
        const qkv = linear(h, W[p + "attn.qkv.weight"], W[p + "attn.qkv.bias"], 3 * C);
        const K = this.K[l], V = this.V[l];
        K.set(qkv.subarray(C, 2 * C), t * C);
        V.set(qkv.subarray(2 * C, 3 * C), t * C);
        const mixed = new Float32Array(C), heads = [];
        for (let hd = 0; hd < H; hd++) {
          const o = hd * D, w = new Float32Array(t + 1);
          let max = -Infinity, sum = 0;
          for (let j = 0; j <= t; j++) {
            let s = 0;
            for (let d = 0; d < D; d++) s += qkv[o + d] * K[j * C + o + d];
            w[j] = s * scale;
            if (w[j] > max) max = w[j];
          }
          for (let j = 0; j <= t; j++) { w[j] = Math.exp(w[j] - max); sum += w[j]; }
          for (let j = 0; j <= t; j++) {
            w[j] /= sum;
            for (let d = 0; d < D; d++) mixed[o + d] += w[j] * V[j * C + o + d];
          }
          heads.push(w);
        }
        attn.push(heads);
        const a = linear(mixed, W[p + "attn.proj.weight"], W[p + "attn.proj.bias"], C);
        for (let i = 0; i < C; i++) x[i] += a[i];
        // --- MLP: the token works on what it gathered ---
        const h2 = layerNorm(x, W[p + "ln2.weight"], W[p + "ln2.bias"]);
        const u = linear(h2, W[p + "mlp.up.weight"], W[p + "mlp.up.bias"], 4 * C);
        for (let i = 0; i < u.length; i++) u[i] = gelu(u[i]);
        const dn = linear(u, W[p + "mlp.down.weight"], W[p + "mlp.down.bias"], C);
        for (let i = 0; i < C; i++) x[i] += dn[i];
      }
      const logits = linear(layerNorm(x, W["ln_f.weight"], W["ln_f.bias"]), W["lm_head.weight"], null, vocab_size);
      this.t++;
      return { logits, attn };
    }

    // Read a whole text. Returns, for every position, the attention rows and
    // the logits (the guess for the character that comes next).
    analyze(text) {
      const ids = this.encode(text).slice(-this.cfg.block_size);
      this.reset();
      const a = { ids: [], chars: [], rows: [], logitsAt: [], logits: null };
      for (const id of ids) this.extend(a, id);
      return a;
    }

    // Add one token to an analysis made by analyze(). Returns false when the
    // context is full (then analyze() a shorter, more recent piece of text).
    extend(a, id) {
      if (this.t >= this.cfg.block_size) return false;
      const r = this.step(id);
      a.ids.push(id);
      a.chars.push(this.chars[id]);
      a.rows.push(r.attn);
      a.logitsAt.push(r.logits);
      a.logits = r.logits;
      return true;
    }

    // Keep writing after analyze()/write(). When the context fills up, slide
    // it: re-read the most recent characters from position 0.
    next(ids, logits, { temperature = 0.8, rand = Math.random } = {}) {
      const p = softmax(logits, temperature);
      let r = rand(), id = p.length - 1;
      for (let i = 0; i < p.length; i++) { r -= p[i]; if (r <= 0) { id = i; break; } }
      ids.push(id);
      if (this.t >= this.cfg.block_size) {
        const keep = ids.slice(-(this.cfg.block_size - 32));
        this.reset();
        let out;
        for (const k of keep) out = this.step(k);
        return { id, logits: out.logits };
      }
      return { id, logits: this.step(id).logits };
    }
  }

  TinyGPT.softmax = softmax;
  root.TinyGPT = TinyGPT;
  if (typeof module !== "undefined") module.exports = TinyGPT;
})(typeof window !== "undefined" ? window : globalThis);
