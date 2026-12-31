// The figures in README.md and docs/PAPER.md, checked against the recorded results.
// Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { weigh } from '../src/weigh.js';
const text = (p) => fs.readFileSync(new URL('../' + p, import.meta.url), 'utf8'),
  info = JSON.parse(text('model/model.json')),
  scores = JSON.parse(text('model/scores.json')),
  readme = text('README.md'),
  paper = text('docs/PAPER.md'),
  t = info.test,
  o = info.other_hospital,
  /** The numbers in one table row, found by its first cell. */
  row = (from, first) => {
    const line = from.split(/\r?\n/).find((l) => l.startsWith(`| ${first} |`));
    assert.ok(line, `no row "${first}"`);
    return line
      .slice(first.length + 3)
      .match(/\d[\d,]*(\.\d+)?/g)
      .map((v) => +v.replaceAll(',', ''));
  },
  percent = (v) => +(v * 100).toFixed(1),
  three = (v) => +v.toFixed(3),
  /** Wilson's 95% range for a share, as training/other_hospital.mjs computes it. */
  wilson = (count, total) => {
    const z = 1.96,
      p = count / total,
      middle = p + z ** 2 / (2 * total),
      half = z * Math.sqrt((p * (1 - p)) / total + z ** 2 / (4 * total ** 2));
    return [middle - half, middle + half].map((v) => v / (1 + z ** 2 / total));
  },
  sick = t.true_positive + t.false_negative,
  well = t.true_negative + t.false_positive;
test('the README gives the recorded results of the first hospital', () => {
  assert.deepEqual(row(readme, 'Pneumonia cases caught (sensitivity)'), [
    percent(t.sensitivity),
    t.true_positive,
    sick,
  ]);
  assert.deepEqual(row(readme, 'Normal X-rays cleared (specificity)'), [percent(t.specificity), t.true_negative, well]);
  assert.deepEqual(row(readme, 'Accuracy'), [percent(t.accuracy)]);
  assert.deepEqual(row(readme, 'AUC'), [three(t.auc)]);
  assert.deepEqual(
    readme
      .match(/wrongly flagged (\d+) of (\d+) normal/)
      .slice(1)
      .map(Number),
    [t.false_positive, well],
  );
  assert.equal(readme.match(/its AUC was higher \(([\d.]+)\)/)[1], info.validation_auc.toFixed(3));
  assert.equal(Math.round(info.parameters / 1000), +readme.match(/about (\d+),000 numbers/)[1]);
});
test('the README gives the recorded results of the second hospital', () => {
  const part = (p) => [percent(p.share), ...p.range.map(percent), p.total];
  assert.deepEqual(row(readme, 'Pneumonia cases flagged'), [percent(t.sensitivity), ...part(o.pneumonia_flagged)]);
  assert.deepEqual(row(readme, 'X-rays with nothing found flagged'), [
    percent(1 - t.specificity),
    ...part(o.nothing_found_flagged),
  ]);
  assert.deepEqual(row(readme, 'AUC, pneumonia against nothing found'), [t.auc, o.auc, ...o.auc_range].map(three));
  assert.equal(readme.match(/guessing \(AUC ([\d.]+)\)/)[1], o.auc_against_other_findings.toFixed(3));
  const all = o.pneumonia_flagged.total + o.nothing_found_flagged.total + o.other_findings_flagged.total;
  assert.ok(readme.includes(`the ${all.toLocaleString('en')} test X-rays of ChestMNIST`));
});
test('the recorded ranges are Wilson ranges of the recorded counts', () => {
  for (const p of [o.pneumonia_flagged, o.nothing_found_flagged, o.other_findings_flagged])
    wilson(p.count, p.total).forEach((v, i) => assert.ok(Math.abs(v - p.range[i]) < 1e-12));
});
test('the result tables of the paper follow from the recorded counts', () => {
  const line = (count, total) => [count, total, percent(count / total), ...wilson(count, total).map(percent)];
  assert.deepEqual(row(paper, 'Sensitivity'), line(t.true_positive, sick));
  assert.deepEqual(row(paper, 'Specificity'), line(t.true_negative, well));
  assert.deepEqual(row(paper, 'Accuracy'), line(t.true_positive + t.true_negative, info.test_images));
  for (const [name, p] of [
    ['Pneumonia flagged', o.pneumonia_flagged],
    ['Nothing found, flagged', o.nothing_found_flagged],
    ['Other findings, flagged', o.other_findings_flagged],
  ])
    assert.deepEqual(row(paper, name), line(p.count, p.total), name);
});
test('the table of other thresholds in the paper follows from the counted scores', () => {
  const { steps, first_hospital: a, other_hospital: b } = scores,
    places = [
      { sick: a.pneumonia, well: a.normal },
      { sick: b.pneumonia, well: b.nothing_found },
    ];
  for (const threshold of ['0.105', '0.25', '0.50', '0.75']) {
    const now = places.map((p) => weigh(p, Math.round(threshold * steps), 0.5));
    assert.deepEqual(
      row(paper, threshold),
      now.flatMap((v) => [percent(v.found), percent(v.false_alarm)]),
      threshold,
    );
  }
  const [, threshold, from, to, of, missed] = paper.match(
      /threshold of ([\d.]+) would have cut the false alarms from (\d+) to (\d+) of (\d+), at the cost of (\d+) missed/,
    ),
    half = weigh(places[0], Math.round(threshold * steps), 0.5);
  assert.deepEqual([+from, +of], [t.false_positive, well]);
  assert.deepEqual([+to, +missed], [half.alarms.count, half.caught.total - half.caught.count]);
});
