// Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Model } from '../src/model.js';
const at = (p) => new URL('../' + p, import.meta.url),
  info = JSON.parse(fs.readFileSync(at('model/model.json'))),
  raw = fs.readFileSync(at('model/weights.bin')),
  model = new Model(info, new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length))),
  px = fs.readFileSync(at('samples/xrays.bin')),
  n = info.size ** 2,
  sample = (i) => Float32Array.from(px.subarray(i * n, i * n + n), (v) => v / 255);
test('the score is exactly the average of the heatmap plus a constant', () =>
  info.samples.forEach((_, i) => {
    const { probability, map, size } = model.predict(sample(i)),
      logit = Math.log(probability / (1 - probability)),
      average = map.reduce((sum, v) => sum + v, 0) / map.length;
    assert.equal(size, 8);
    assert.equal(map.length, 64);
    assert.ok(Math.abs(logit - (model.bias + average)) < 1e-6, `${logit} vs ${model.bias + average}`);
  }));
test('a change in one corner of the picture moves the heatmap in that corner only', () => {
  // One cell of the heatmap sees 38 by 38 pixels, so 8 pixels in a corner reach 3 cells along each side.
  const plain = new Float32Array(n).fill(0.5),
    before = model.predict(plain).map;
  for (const [name, top, left, rows, columns] of [
    ['top right', 0, 56, [0, 1, 2], [5, 6, 7]],
    ['bottom left', 56, 0, [5, 6, 7], [0, 1, 2]],
  ]) {
    const marked = plain.slice();
    for (let y = top; y < top + 8; y++) for (let x = left; x < left + 8; x++) marked[y * 64 + x] = 1;
    const after = model.predict(marked).map,
      moved = [...after.keys()].filter((i) => after[i] !== before[i]);
    assert.ok(moved.length > 0, name);
    for (const i of moved) assert.ok(rows.includes(i >> 3) && columns.includes(i & 7), `${name}: cell ${i} moved`);
  }
});
test('a picture of another size is refused', () => {
  for (const length of [0, 28 * 28, n - 1, n + 1])
    assert.throws(() => model.predict(new Float32Array(length).fill(0.5)), /64 by 64/, `${length} values`);
});
