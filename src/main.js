// Chest X-ray Pneumonia Detector. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import { Model } from './model.js';
const $ = (id) => document.getElementById(id),
  pct = (v) => (v * 100).toFixed(1) + '%';
let model, current;
const picture = (gray, s) => {
  const c = document.createElement('canvas');
  c.width = c.height = s;
  const g = c.getContext('2d'),
    d = g.createImageData(s, s);
  gray.forEach((v, i) => d.data.set([v * 255, v * 255, v * 255, 255], i * 4));
  g.putImageData(d, 0, 0);
  return c;
};
function heat({ map, size }) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const g = c.getContext('2d'),
    d = g.createImageData(size, size),
    top = Math.max(...map.map(Math.abs), 1e-6);
  map.forEach((v, i) => d.data.set([...(v > 0 ? [255, 138, 61] : [79, 163, 227]), (Math.abs(v) / top) * 255], i * 4));
  g.putImageData(d, 0, 0);
  return c;
}
function draw() {
  if (!current) return;
  const g = $('view').getContext('2d');
  g.globalAlpha = 1;
  g.imageSmoothingQuality = 'high';
  g.drawImage(current.image, 0, 0, 640, 640);
  g.globalAlpha = $('mix').value / 100;
  g.drawImage(current.heat, 0, 0, 640, 640);
  g.globalAlpha = 1;
}
function read(gray, image, truth) {
  const r = model.predict(gray),
    t = model.info.threshold,
    hit = r.probability >= t;
  current = { image, heat: heat(r) };
  draw();
  $('verdict').textContent = hit ? 'Signs that match pneumonia' : 'No signs of pneumonia found';
  $('dot').style.left = r.probability * 100 + '%';
  $('cut').style.left = t * 100 + '%';
  $('why').textContent =
    `The model's score is ${r.probability.toFixed(2)}. It flags anything from ${t.toFixed(2)} up. ${truth === undefined ? 'This is not a diagnosis.' : `The dataset labels this X-ray ${truth ? 'pneumonia' : 'normal'}, so the model is ${hit === !!truth ? 'right' : 'wrong'} here.`}`;
}
const press = (b) => {
  for (const x of $('films').children) x.setAttribute('aria-pressed', x === b);
};
$('mix').oninput = draw;
$('file').onchange = async (e) => {
  const f = e.target.files[0];
  e.target.value = '';
  if (!f || !model) return;
  try {
    const img = await createImageBitmap(f),
      s = model.info.size,
      m = Math.min(img.width, img.height),
      crop = (n) => {
        const c = document.createElement('canvas');
        c.width = c.height = n;
        const g = c.getContext('2d', { willReadFrequently: true });
        g.imageSmoothingQuality = 'high';
        g.drawImage(img, (img.width - m) / 2, (img.height - m) / 2, m, m, 0, 0, n, n);
        return c;
      };
    const px = crop(s).getContext('2d').getImageData(0, 0, s, s).data,
      gray = Float32Array.from(
        { length: s * s },
        (_, i) => (px[i * 4] * 0.299 + px[i * 4 + 1] * 0.587 + px[i * 4 + 2] * 0.114) / 255,
      );
    press(null);
    read(gray, picture(gray, s));
    $('msg').textContent =
      'Your image stays on this device. Pictures that are not chest X-rays still get a score, but it means nothing.';
  } catch {
    $('msg').textContent = 'That file could not be opened as an image. Try a PNG or JPEG.';
  }
};
try {
  model = await Model.load('model/');
  const { size: s, samples, test: t, test_images: n } = model.info,
    raw = new Uint8Array(await (await fetch('samples/xrays.bin')).arrayBuffer());
  samples.forEach((x, i) => {
    const gray = Float32Array.from(raw.subarray(i * s * s, (i + 1) * s * s), (v) => v / 255),
      img = picture(gray, s),
      b = document.createElement('button');
    b.append(img, x.label ? 'Pneumonia' : 'Normal');
    b.onclick = () => {
      press(b);
      read(gray, img, x.label);
      $('msg').textContent = 'Your image stays on this device.';
    };
    $('films').append(b);
  });
  $('films').children[3].click();
  $('results').textContent =
    `On ${n} test X-rays it never saw in training, it was right ${pct(t.accuracy)} of the time. It caught ${pct(t.sensitivity)} of pneumonia cases and correctly cleared ${pct(t.specificity)} of normal ones.`;
  $('table').innerHTML =
    `<tr><th>Pneumonia</th><td>${t.true_positive}</td><td>${t.false_negative} missed</td></tr><tr><th>Normal</th><td>${t.false_positive} false alarms</td><td>${t.true_negative}</td></tr>`;
  const o = model.info.other_hospital;
  $('elsewhere').textContent =
    `No, not well. The same model, unchanged, scored ${o.nothing_found_flagged.total.toLocaleString('en')} X-rays with no findings and ${o.pneumonia_flagged.total} with pneumonia from the NIH hospital. It flagged ${pct(o.pneumonia_flagged.share)} of the pneumonia cases, but also ${pct(o.nothing_found_flagged.share)} of those with nothing found.`;
  $('compare').innerHTML =
    `<tr><th>Pneumonia caught</th><td>${pct(t.sensitivity)}</td><td>${pct(o.pneumonia_flagged.share)}</td></tr><tr><th>False alarms</th><td>${pct(1 - t.specificity)}</td><td>${pct(o.nothing_found_flagged.share)}</td></tr><tr><th>AUC (0.5 is guessing)</th><td>${t.auc.toFixed(3)}</td><td>${o.auc.toFixed(3)}</td></tr>`;
} catch (e) {
  $('verdict').textContent = 'The model could not be loaded';
  $('why').textContent = 'Reload the page. If you opened the file directly, start a local web server first.';
  console.error(e);
}
