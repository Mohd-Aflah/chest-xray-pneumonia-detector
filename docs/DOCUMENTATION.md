# Chest X-ray Pneumonia Detector: documentation

## Files

| File | Purpose |
|---|---|
| `src/model.js` | Runs the network in the browser |
| `src/main.js` | The page |
| `src/weigh.js` | What a threshold means at each hospital |
| `site/` | Menu, address and chapters of the site, and `build.mjs`, which writes the documentation pages |
| `docs/PAPER.md` | The research paper: question, method, data, results, limits and references |
| `kit/` | Shared frame, typeface and icons |
| `training/train.py` | Training and testing |
| `training/other_hospital.py` | Takes the test X-rays of both hospitals out of their files |
| `training/other_hospital.mjs` | Scores them with the browser model |
| `model/weights.bin` | Trained weights, 32-bit floats |
| `model/model.json` | Network shape, threshold and test results |
| `model/scores.json` | How many test X-rays got each score, at both hospitals |
| `samples/xrays.bin` | Six test X-rays, 64 by 64 bytes each |
| `test/model.test.js` | Tests |

## Training it yourself

1. Download `pneumoniamnist_64.npz` (21 MB) from [Zenodo](https://zenodo.org/records/10519652).
2. Run:

```bash
pip install -r training/requirements.txt
python training/train.py pneumoniamnist_64.npz
```

It takes about ten minutes on a laptop without a graphics card. Exact numbers can vary slightly between machines.

## How it was trained

- 4,708 training, 524 validation and 624 test X-rays, using the dataset's own split
- Small random turns, zooms, shifts and brightness changes
- Classes weighted, because three quarters of the training X-rays show pneumonia
- The best pass and the threshold were chosen on the validation set. The test set was used once, at the end

## Testing on the second hospital

This runs on GitHub in `.github/workflows/other-hospital.yml`. To run it yourself, download `chestmnist_64.npz` (402 MB) and `pneumoniamnist_64.npz` (21 MB) from [Zenodo](https://zenodo.org/records/10519652) into `training/data`, then:

```bash
python training/other_hospital.py
node training/other_hospital.mjs
```

Nothing was tuned on these X-rays. The threshold of 0.105 is the one chosen on the first hospital's validation set.

## Using the model in code

```js
import { Model } from './src/model.js';
const model = await Model.load('model/');
const { probability, map } = model.predict(gray); // 64 x 64 values from 0 to 1
```

The `probability` is a score, not the chance that someone has pneumonia.

## Support

support@aflah.xyz

Copyright © 2026 Mohammed Aflah
