// Chest X-ray Pneumonia Detector. Copyright (c) 2026 Mohammed Aflah. MIT Licence.
import { Model } from './model.js';
import { curve, weigh } from './weigh.js';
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
    `The model's score is ${r.probability.toFixed(2)}. It flags anything from ${t.toFixed(3)} up. ${truth === undefined ? 'This is not a diagnosis.' : `The dataset labels this X-ray ${truth ? 'pneumonia' : 'normal'}, so the model is ${hit === !!truth ? 'right' : 'wrong'} here.`}`;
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
  const o = model.info.other_hospital,
    whole = (v) => v.toLocaleString('en'),
    range = ([low, high], f) => `${f(low)} to ${f(high)}`,
    row = (name, ...cells) => {
      const tr = document.createElement('tr'),
        th = Object.assign(document.createElement('th'), { scope: 'row', textContent: name });
      tr.append(
        th,
        ...cells.map(([value, detail]) => {
          const td = document.createElement('td');
          td.append(
            Object.assign(document.createElement('strong'), { textContent: value }),
            Object.assign(document.createElement('small'), { textContent: detail }),
          );
          return td;
        }),
      );
      return tr;
    },
    part = (p) => [pct(p.share), `${whole(p.count)} of ${whole(p.total)}, range ${range(p.range, pct)}`];
  $('elsewhere').textContent =
    `The same network, unchanged, read ${whole(o.nothing_found_flagged.total)} X-rays with no findings and ${o.pneumonia_flagged.total} with pneumonia from the NIH hospital. At home it looks excellent. Elsewhere it is little better than guessing.`;
  $('compare').replaceChildren(
    row(
      'Pneumonia caught',
      [pct(t.sensitivity), `${t.true_positive} of ${t.true_positive + t.false_negative}`],
      part(o.pneumonia_flagged),
    ),
    row(
      'False alarms, on X-rays with nothing found',
      [pct(1 - t.specificity), `${t.false_positive} of ${t.false_positive + t.true_negative}`],
      part(o.nothing_found_flagged),
    ),
    row('Flagged with other findings', ['Not measured', 'The first set has none'], part(o.other_findings_flagged)),
    row(
      'AUC, where 0.5 is guessing',
      [t.auc.toFixed(3), `${n} X-rays`],
      [o.auc.toFixed(3), `range ${range(o.auc_range, (v) => v.toFixed(3))}`],
    ),
  );
  const { steps, first_hospital: f, other_hospital: h } = await (await fetch('model/scores.json')).json(),
    places = [
      { sick: f.pneumonia, well: f.normal },
      { sick: h.pneumonia, well: h.nothing_found },
    ],
    published = Math.round(model.info.threshold * steps),
    // The drawing is 300 by 300 with room for the axes.
    X = (v) => 42 + v * 300,
    Y = (v) => 310 - v * 300,
    paths = places.map(
      (p, i) =>
        `<path class="${'az'[i]}" d="M${curve(p)
          .map(([x, y]) => `${X(x).toFixed(1)} ${Y(y).toFixed(1)}`)
          .join('L')}"/>`,
    );
  const weighAll = () => {
    const step = +$('from').value,
      common = $('common').value / 100,
      now = places.map((p) => weigh(p, step, common));
    $('from-now').textContent = (step / steps).toFixed(3);
    $('common-now').textContent = `${$('common').value} in 100`;
    $('curve').innerHTML =
      `<svg viewBox="0 0 352 350" role="img" aria-label="False alarms against pneumonia caught, one curve for each hospital">${[0, 0.25, 0.5, 0.75, 1]
        .map(
          (v) =>
            `<path class="grid" style="stroke-width:1" d="M42 ${Y(v)}H342M${X(v)} 10V310"/><text x="36" y="${Y(v) + 4}" text-anchor="end">${v * 100}%</text><text x="${X(v)}" y="327" text-anchor="${v === 1 ? 'end' : 'middle'}">${v * 100}%</text>`,
        )
        .join(
          '',
        )}<path class="guess" style="stroke-width:1.5" d="M42 310L342 10"/>${paths.join('')}${now.map((v, i) => `<circle class="${'az'[i]}" cx="${X(v.false_alarm)}" cy="${Y(v.found)}" r="6"/>`).join('')}<text x="192" y="346" text-anchor="middle">False alarms. Up: pneumonia caught</text></svg>`;
    const counted = (v) => `${whole(v.count)} of ${whole(v.total)}`;
    $('weighed').replaceChildren(
      row('Pneumonia caught', ...now.map((v) => [pct(v.found), counted(v.caught)])),
      row('False alarms', ...now.map((v) => [pct(v.false_alarm), counted(v.alarms)])),
      row(
        'A flag is right',
        ...now.map((v) =>
          v.believed === null
            ? ['No flags', 'Nothing scores this high']
            : [pct(v.believed), `if ${$('common').value} in 100 X-rays show pneumonia`],
        ),
      ),
    );
    const [, there] = now;
    $('advice').textContent =
      there.believed === null
        ? 'At this threshold nothing is flagged at the second hospital, so every case is missed there.'
        : `At the second hospital, knowing that an X-ray was flagged moves the chance of pneumonia from ${pct(common)} to ${pct(there.believed)}. No threshold repairs a score that does not separate the two groups.`;
  };
  Object.assign($('from'), { min: 1, max: steps - 1, value: published });
  $('published').textContent = (published / steps).toFixed(3);
  $('from').oninput = $('common').oninput = weighAll;
  weighAll();
} catch (e) {
  $('verdict').textContent = 'The model could not be loaded';
  $('why').textContent = 'Reload the page. If you opened the file directly, start a local web server first.';
  console.error(e);
}
