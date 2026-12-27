# Chest X-ray Pneumonia Detector: documentation

## Files

| File | Purpose |
|---|---|
| `src/model.js` | Runs the network in the browser |
| `src/main.js` | The page |
| `training/train.py` | Training and testing |
| `model/weights.bin` | Trained weights, 32-bit floats |
| `model/model.json` | Network shape, threshold and test results |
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
