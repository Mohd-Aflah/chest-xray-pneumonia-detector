import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Model } from '../src/model.js';
import { curve, weigh } from '../src/weigh.js';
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
test('results from the other hospital are consistent', () => {
  const o = info.other_hospital;
  for (const part of [o.pneumonia_flagged, o.nothing_found_flagged, o.other_findings_flagged]) {
    assert.ok(Math.abs(part.share - part.count / part.total) < 1e-9);
    assert.ok(part.range[0] < part.share && part.share < part.range[1]);
  }
  const total = o.pneumonia_flagged.total + o.nothing_found_flagged.total + o.other_findings_flagged.total;
  assert.equal(total, 22433);
  assert.ok(o.auc_range[0] < o.auc && o.auc < o.auc_range[1]);
});
test('the counted scores give the reported results', () => {
  const { steps, first_hospital: a, other_hospital: b } = JSON.parse(fs.readFileSync(at('model/scores.json'))),
    cut = Math.round(info.threshold * steps),
    flagged = (counts) => counts.slice(cut).reduce((sum, v) => sum + v, 0),
    all = (counts) => counts.reduce((sum, v) => sum + v, 0);
  assert.deepEqual([flagged(a.pneumonia), all(a.pneumonia)], [info.test.true_positive, 390]);
  assert.deepEqual([flagged(a.normal), all(a.normal)], [info.test.false_positive, 234]);
  for (const [counts, part] of [
    [b.pneumonia, info.other_hospital.pneumonia_flagged],
    [b.nothing_found, info.other_hospital.nothing_found_flagged],
    [b.other_findings, info.other_hospital.other_findings_flagged],
  ])
    assert.deepEqual([flagged(counts), all(counts)], [part.count, part.total]);
});
test('a threshold is weighed correctly', () => {
  const place = { sick: [1, 1, 8], well: [6, 2, 2] },
    now = weigh(place, 2, 0.1);
  assert.equal(now.found, 0.8);
  assert.equal(now.false_alarm, 0.2);
  assert.ok(Math.abs(now.believed - 0.08 / 0.26) < 1e-12);
  assert.equal(weigh(place, 3, 0.1).believed, null);
  assert.deepEqual([curve(place)[0], curve(place).at(-1)], [
    [0, 0],
    [1, 1],
  ]);
});
test('the area under each curve matches the reported AUC', () => {
  const { first_hospital: a, other_hospital: b } = JSON.parse(fs.readFileSync(at('model/scores.json'))),
    area = (place) => {
      const c = curve(place);
      return c.slice(1).reduce((sum, [x, y], i) => sum + (x - c[i][0]) * ((y + c[i][1]) / 2), 0);
    };
  assert.ok(Math.abs(area({ sick: a.pneumonia, well: a.normal }) - info.test.auc) < 0.01);
  assert.ok(Math.abs(area({ sick: b.pneumonia, well: b.nothing_found }) - info.other_hospital.auc) < 0.01);
});
