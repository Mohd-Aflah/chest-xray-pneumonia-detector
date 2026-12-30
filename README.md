# Chest X-ray Pneumonia Detector

A small neural network that scores chest X-rays for signs of pneumonia and shows which areas drove the score. It runs entirely in your browser. For learning only, not for diagnosis.

![Every threshold at two hospitals](docs/pictures/threshold.png)

**Live:** https://xray.aflah.xyz/ · **Documentation:** https://xray.aflah.xyz/documentation/ · **Paper:** [docs/PAPER.md](docs/PAPER.md)

| An X-ray with the heatmap behind its score | Two hospitals compared, dark theme | Documentation in the site |
|---|---|---|
| ![An X-ray with the heatmap behind its score](docs/pictures/xray.png) | ![Two hospitals compared, dark theme](docs/pictures/hospitals-dark.png) | ![Documentation in the site](docs/pictures/documentation.png) |

## Features

- Heatmap of what pushed the score up or down
- Move the threshold and see cases caught, false alarms and how often a flag is right, at both hospitals
- Tested on 22,433 X-rays from a second hospital, with the poor result shown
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

The weak point is false alarms: it wrongly flagged 51 of 234 normal X-rays. 

### Results at another hospital

The same model and threshold, unchanged, on the 22,433 test X-rays of ChestMNIST, which come from the NIH hospital in the United States. Brackets hold 95% ranges:

| Measure | Children, Guangzhou | NIH, United States |
|---|---|---|
| Pneumonia cases flagged | 100% | 69.0% (62.9% to 74.5%) of 242 |
| X-rays with nothing found flagged | 21.8% | 51.6% (50.7% to 52.5%) of 11,928 |
| AUC, pneumonia against nothing found | 0.985 | 0.633 (0.598 to 0.668) |

**The model does not carry over.** An AUC of 0.5 is guessing. Against X-rays that show other findings instead, it was no better than guessing (AUC 0.517), so it reacts to unusual lungs more than to pneumonia. A [2018 study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6219764) also found that pneumonia models often scored lower at outside hospitals.

The NIH labels were taken from report text by software and contain mistakes, and its patients are mostly adults, so the hospital is not the only difference. Some patients have several X-rays in the set, which makes the true ranges wider than shown.

## Test it

```bash
npm test
```

The tests check that the browser gives the same answers as PyTorch on the sample X-rays, that the reported results for both hospitals add up, and that the counted scores give the same results and curves.

## How it works

![Architecture of Chest X-ray Pneumonia Detector](docs/architecture.svg)

Four convolution layers feed an average over the picture, so the score is exactly the average of the heatmap plus a constant. That makes the heatmap a true account of the score, known as class activation mapping. The network has about 79,000 numbers and takes a fraction of a second.

## Limits

- Not a medical device. Never use it to make a health decision
- It does not work well elsewhere. All training X-rays came from children aged one to five at one hospital in Guangzhou, and results at a second hospital were poor
- Images are shrunk to 64 by 64 pixels, which loses fine detail
- It gives any picture a score, even one that is not a chest X-ray
- The heatmap shows what the network used, which is not always where the disease is
- On validation X-rays its AUC was higher (0.997) than on the test set, a sign that new data is harder

## Documentation

| Page | What it answers |
|---|---|
| [Overview](https://xray.aflah.xyz/documentation/overview/) | What the network does and why its heatmap is a true account of the score. |
| [Run it and results](https://xray.aflah.xyz/documentation/results/) | Start it on your computer, and what happened at the first and the second hospital. |
| [Training](https://xray.aflah.xyz/documentation/training/) | How the network was trained, and how to train and test it again. |
| [Code](https://xray.aflah.xyz/documentation/code/) | Where everything is, and how to use the model in your own page. |
| [Limits](https://xray.aflah.xyz/documentation/limits/) | What it must not be used for, and why. |
| [Research paper](https://xray.aflah.xyz/documentation/paper/) | Question, method, data, results, failures and references. |

The pages are built from this file and [docs/DOCUMENTATION.md](docs/DOCUMENTATION.md) by `node site/build.mjs`, and the tests fail when they are out of date.

## Credits

- Typeface [Public Sans](https://github.com/uswds/public-sans), SIL Open Font Licence, and icons from [Phosphor](https://phosphoricons.com), MIT
- Data: PneumoniaMNIST from [MedMNIST v2](https://medmnist.com), Yang et al., Scientific Data 2023, CC BY 4.0. The six included samples come from it
- Second hospital: ChestMNIST, also from MedMNIST v2, CC BY 4.0, made from NIH ChestX-ray14 (Wang et al., CVPR 2017)
- Original X-rays: Kermany et al., Cell 2018, CC BY 4.0

## Support

Questions or bugs: [support@aflah.xyz](mailto:support@aflah.xyz)

## Licence and copyright

Copyright © 2026 Mohammed Aflah ([aflah.xyz](https://aflah.xyz)). Released under the [MIT Licence](LICENSE). Third-party parts keep their own licences.
