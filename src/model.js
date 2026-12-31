// Runs the trained network in plain JavaScript. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
export class Model {
  constructor(info, weights) {
    let o = 0;
    const take = (n) => weights.subarray(o, (o += n));
    this.info = info;
    this.convs = info.layers.map(([i, n]) => ({ i, n, w: take(i * n * 9), b: take(n) }));
    this.head = take(info.layers.at(-1)[1]);
    this.bias = take(1)[0];
    if (o !== weights.length) throw new Error('Weights do not match the model description.');
  }
  static async load(base) {
    const [i, w] = await Promise.all([fetch(base + 'model.json'), fetch(base + 'weights.bin')]);
    if (!i.ok || !w.ok) throw new Error('Model files are missing.');
    return new Model(await i.json(), new Float32Array(await w.arrayBuffer()));
  }
  /** gray: size x size values from 0 to 1. Returns the probability and a heatmap of evidence for pneumonia. */
  predict(gray) {
    const { mean, std } = this.info;
    let s = this.info.size,
      x = Float32Array.from(gray, (v) => (v - mean) / std);
    if (x.length !== s * s) throw new Error(`The picture must be ${s} by ${s} values.`);
    this.convs.forEach((c, l) => {
      x = conv(x, s, c);
      if (l < this.convs.length - 1) {
        x = pool(x, s, c.n);
        s >>= 1;
      }
    });
    const map = new Float32Array(s * s),
      n = this.head.length;
    for (let k = 0; k < n; k++) for (let p = 0; p < s * s; p++) map[p] += this.head[k] * x[k * s * s + p];
    let logit = this.bias;
    for (const v of map) logit += v / map.length; // the score is exactly the average of the map plus a constant
    return { probability: 1 / (1 + Math.exp(-logit)), map, size: s };
  }
}
function conv(x, s, { i: I, n: N, w, b }) {
  const out = new Float32Array(N * s * s),
    p = s + 2,
    pad = new Float32Array(I * p * p);
  for (let c = 0; c < I; c++)
    for (let y = 0; y < s; y++) pad.set(x.subarray((c * s + y) * s, (c * s + y + 1) * s), (c * p + y + 1) * p + 1);
  for (let n = 0; n < N; n++) {
    const o0 = n * s * s;
    for (let c = 0; c < I; c++) {
      const k = (n * I + c) * 9,
        [a, d, e, f, g, h, i, j, l] = w.subarray(k, k + 9),
        q = c * p * p;
      for (let y = 0; y < s; y++) {
        let r = q + y * p,
          o = o0 + y * s;
        for (let m = 0; m < s; m++, r++, o++)
          out[o] +=
            a * pad[r] +
            d * pad[r + 1] +
            e * pad[r + 2] +
            f * pad[r + p] +
            g * pad[r + p + 1] +
            h * pad[r + p + 2] +
            i * pad[r + 2 * p] +
            j * pad[r + 2 * p + 1] +
            l * pad[r + 2 * p + 2];
      }
    }
    for (let o = o0; o < o0 + s * s; o++) out[o] = Math.max(0, out[o] + b[n]);
  }
  return out;
}
function pool(x, s, n) {
  const h = s >> 1,
    out = new Float32Array(n * h * h);
  for (let c = 0, o = 0; c < n; c++)
    for (let y = 0; y < h; y++)
      for (let k = 0; k < h; k++) {
        const i = (c * s + 2 * y) * s + 2 * k;
        out[o++] = Math.max(x[i], x[i + 1], x[i + s], x[i + s + 1]);
      }
  return out;
}
