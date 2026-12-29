// Scores the published model on X-rays from a second hospital. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
// The model and its threshold are used exactly as published. Run training/other_hospital.py first.
import fs from 'node:fs';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import { Model } from '../src/model.js';

const WORKERS = 4;
const DRAWS = 2000;
const NOTHING_FOUND = 0;
const HAS_PNEUMONIA = 1;
const OTHER = 2;
const at = (path) => new URL(path, import.meta.url);
const infoFile = at('../model/model.json');
const info = JSON.parse(fs.readFileSync(infoFile));
const pixels = info.size ** 2;

/** Scores for some of the X-rays, read from the file one at a time. */
function score(from, to) {
  const raw = fs.readFileSync(at('../model/weights.bin'));
  const model = new Model(info, new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length)));
  const file = fs.openSync(at('data/other_hospital_images.bin'));
  const bytes = new Uint8Array(pixels);
  const out = new Float64Array(to - from);
  for (let i = from; i < to; i++) {
    fs.readSync(file, bytes, 0, pixels, i * pixels);
    out[i - from] = model.predict(Float32Array.from(bytes, (v) => v / 255)).probability;
  }
  fs.closeSync(file);
  return out;
}

function scoreAll(count) {
  const edge = (i) => Math.round((i * count) / WORKERS);
  const parts = Array.from({ length: WORKERS }, (_, i) => {
    const worker = new Worker(new URL(import.meta.url), { workerData: [edge(i), edge(i + 1)] });
    return new Promise((done, fail) => worker.once('message', done).once('error', fail));
  });
  return Promise.all(parts).then((lists) => lists.flatMap((list) => [...list]));
}

/** The chance that a random pneumonia X-ray scores above a random other one. Ties count half. */
export function auc(sick, well) {
  const all = [...sick.map((v) => [v, 1]), ...well.map((v) => [v, 0])].sort((a, b) => a[0] - b[0]);
  let ranks = 0;
  for (let i = 0, end; i < all.length; i = end) {
    for (end = i; end < all.length && all[end][0] === all[i][0];) end++;
    for (let k = i; k < end; k++) if (all[k][1]) ranks += (i + end + 1) / 2;
  }
  return (ranks - (sick.length * (sick.length + 1)) / 2) / (sick.length * well.length);
}

/** Wilson's 95% range for a share. */
function share(count, total) {
  const z = 1.96;
  const p = count / total;
  const middle = p + z ** 2 / (2 * total);
  const half = z * Math.sqrt((p * (1 - p)) / total + z ** 2 / (4 * total ** 2));
  return { count, total, share: p, range: [middle - half, middle + half].map((v) => v / (1 + z ** 2 / total)) };
}

/** A small repeatable random source (mulberry32). */
function dice(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function aucRange(sick, well) {
  const roll = dice(7);
  const again = (list) => list.map(() => list[Math.floor(roll() * list.length)]);
  const draws = Array.from({ length: DRAWS }, () => auc(again(sick), again(well))).sort((a, b) => a - b);
  return [0.025, 0.975].map((part) => draws[Math.round(part * (DRAWS - 1))]);
}

if (isMainThread) {
  const groups = fs.readFileSync(at('data/other_hospital_groups.bin'));
  const scores = await scoreAll(groups.length);
  const of = (group) => scores.filter((_, i) => groups[i] === group);
  const [well, sick, other] = [NOTHING_FOUND, HAS_PNEUMONIA, OTHER].map(of);
  const flagged = (list) => share(list.filter((v) => v >= info.threshold).length, list.length);
  info.other_hospital = {
    name: 'NIH Clinical Center, adults and children, United States',
    pneumonia_flagged: flagged(sick),
    nothing_found_flagged: flagged(well),
    other_findings_flagged: flagged(other),
    auc: auc(sick, well),
    auc_range: aucRange(sick, well),
    auc_against_other_findings: auc(sick, other),
  };
  fs.writeFileSync(infoFile, JSON.stringify(info, null, 1));
  console.log(JSON.stringify(info.other_hospital, null, 1));
} else {
  parentPort.postMessage(score(...workerData));
}
