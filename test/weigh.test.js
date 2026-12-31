// Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { curve, flagged, weigh } from '../src/weigh.js';
const at = (p) => new URL('../' + p, import.meta.url),
  { steps, first_hospital: a, other_hospital: b } = JSON.parse(fs.readFileSync(at('model/scores.json'))),
  places = [
    { sick: a.pneumonia, well: a.normal },
    { sick: b.pneumonia, well: b.nothing_found },
  ];
test('scores at or above a step are flagged, and the others are not', () => {
  assert.deepEqual(flagged([1, 2, 3, 4], 0), { count: 10, total: 10 });
  assert.deepEqual(flagged([1, 2, 3, 4], 2), { count: 7, total: 10 });
  assert.deepEqual(flagged([1, 2, 3, 4], 4), { count: 0, total: 10 });
});
test('a higher threshold never catches more cases and never raises more false alarms', () => {
  for (const place of places) {
    assert.equal(place.sick.length, steps);
    assert.equal(place.well.length, steps);
    for (let step = 1; step <= steps; step++) {
      const lower = weigh(place, step - 1, 0.1),
        higher = weigh(place, step, 0.1);
      assert.ok(higher.found <= lower.found && higher.false_alarm <= lower.false_alarm, `step ${step}`);
    }
  }
});
test('the curve has one point for each threshold and runs from no flags to all flags', () => {
  for (const place of places) {
    const points = curve(place);
    assert.equal(points.length, steps + 1);
    assert.deepEqual(
      [points[0], points.at(-1)],
      [
        [0, 0],
        [1, 1],
      ],
    );
    points.slice(1).forEach(([x, y], i) => assert.ok(x >= points[i][0] && y >= points[i][1], `point ${i + 1}`));
  }
});
test('how far a flag can be believed depends on how common pneumonia is', () => {
  const place = { sick: [2, 8], well: [8, 2] }; // catches 80%, false alarms 20%
  assert.ok(Math.abs(weigh(place, 1, 0.5).believed - 0.8) < 1e-12);
  assert.ok(Math.abs(weigh(place, 1, 0.01).believed - 0.008 / (0.008 + 0.198)) < 1e-12);
  assert.ok(weigh(place, 1, 0.01).believed < weigh(place, 1, 0.1).believed);
});
test('a score that does not separate the two groups leaves the chance of pneumonia where it was', () => {
  const place = { sick: [3, 5, 2], well: [30, 50, 20] };
  for (const common of [0.01, 0.1, 0.5])
    for (const step of [0, 1, 2]) assert.ok(Math.abs(weigh(place, step, common).believed - common) < 1e-12);
});
