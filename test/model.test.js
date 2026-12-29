import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Model } from '../src/model.js';
const at = (p) => new URL('../' + p, import.meta.url),
  info = JSON.parse(fs.readFileSync(at('model/model.json'))),
  raw = fs.readFileSync(at('model/weights.bin')),
  model = new Model(info, new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length))),
  px = fs.readFileSync(at('samples/xrays.bin')),
  n = info.size ** 2;
test('browser model gives the same answers as PyTorch', () =>
  info.samples.forEach((s, i) => {
    const p = model.predict(Float32Array.from(px.subarray(i * n, i * n + n), (v) => v / 255)).probability;
    assert.ok(Math.abs(p - s.probability) < 1e-4, `${p} vs ${s.probability}`);
  }));
test('one prediction is fast', () => {
  const t = performance.now();
  model.predict(new Float32Array(n));
  assert.ok(performance.now() - t < 1000);
});
test('wrong weights are rejected', () => assert.throws(() => new Model(info, new Float32Array(10))));
test('reported results are consistent', () => {
  const t = info.test;
  assert.equal(t.true_positive + t.true_negative + t.false_positive + t.false_negative, info.test_images);
  assert.ok(Math.abs(t.accuracy - (t.true_positive + t.true_negative) / info.test_images) < 1e-9);
});
