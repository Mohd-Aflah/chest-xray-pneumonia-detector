# Chest X-ray Pneumonia Detector

A small neural network that scores chest X-rays for signs of pneumonia and shows which areas drove the score. It runs entirely in your browser. For learning only, not for diagnosis.

![Chest X-ray Pneumonia Detector screenshot](docs/screenshot.png)

**Live demo:** https://mohd-aflah.github.io/chest-xray-pneumonia-detector/

## Features

- Heatmap of what pushed the score up or down
- Runs on your device, so X-rays are never uploaded
- Six test X-rays included, with their true labels
- Full training code
- Network written in plain JavaScript, checked against PyTorch

## Run it

It is a static site, so any web server works:

```bash
npx serve .
```

Then open the address it prints.

### Results

Measured on the 624 test X-rays, which were not used for training or for choosing settings:

| Measure | Result |
|---|---|
| Pneumonia cases caught (sensitivity) | 100% (390 of 390) |
| Normal X-rays cleared (specificity) | 78.2% (183 of 234) |
| Accuracy | 91.8% |
| AUC | 0.985 |

The weak point is false alarms: it wrongly flagged 51 of 234 normal X-rays. Catching every case in this test set does not mean it would do so elsewhere.

## Test it

```bash
npm test
```

The tests check that the browser gives the same answers as PyTorch on the sample X-rays, and that the reported results add up.

## How it works

Four convolution layers feed an average over the picture, so the score is exactly the average of the heatmap plus a constant. That makes the heatmap a true account of the score, known as class activation mapping. The network has about 79,000 numbers and takes a fraction of a second.

More detail is in [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md).

## Limits

- Not a medical device. Never use it to make a health decision
- All training X-rays came from children aged one to five at one hospital in Guangzhou, so results on adults or other hospitals are unknown
- Images are shrunk to 64 by 64 pixels, which loses fine detail
- It gives any picture a score, even one that is not a chest X-ray
- The heatmap shows what the network used, which is not always where the disease is
- On validation X-rays its AUC was higher (0.997) than on the test set, a sign that new data is harder

## Credits

- Data: PneumoniaMNIST from [MedMNIST v2](https://medmnist.com), Yang et al., Scientific Data 2023, CC BY 4.0. The six included samples come from it
- Original X-rays: Kermany et al., Cell 2018, CC BY 4.0

## Support

Questions or bugs: [support@aflah.xyz](mailto:support@aflah.xyz)

## Licence and copyright

Copyright © 2026 Mohammed Aflah ([aflah.xyz](https://aflah.xyz)). Released under the [MIT Licence](LICENSE). Third-party parts keep their own licences.
