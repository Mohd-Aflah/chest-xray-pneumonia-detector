# A small pneumonia classifier that works at one hospital and fails at a second one

Mohammed Aflah, 2026. Technical report, not peer reviewed.

## Abstract

Networks that detect pneumonia on chest X-rays often look excellent on test pictures from the hospital that supplied the training pictures. This report asks what happens to such a network at another hospital when nothing is changed. A convolutional network with 78,785 numbers was trained on 4,708 X-rays of children from Guangzhou, shrunk to 64 by 64 pixels. On 624 test X-rays from the same source it reached an area under the ROC curve (AUC) of 0.985, caught all 390 pneumonia cases and cleared 183 of 234 normal X-rays. The same weights and the same threshold were then applied to 22,433 X-rays from the NIH hospital in the United States. There the AUC against X-rays with nothing found was 0.633 (95% range 0.598 to 0.668), and against X-rays with other findings it was 0.517, close to guessing. The network reacts to unusual lungs more than to pneumonia. The method is standard. The value of the work is the unflattering second test, which is published in full with the scores behind it.

## Introduction

A classifier is normally tested on pictures from the same source as its training pictures. This hides a risk: the network may learn marks of that source, such as the machine, the way of cropping, or the age of the patients, and not the disease.

This project puts two questions to a small network:

1. How well does it tell pneumonia from normal X-rays on held-out pictures of its own source?
2. How much of that is left at a second hospital, with the weights and the threshold left alone?

Nothing in the network is new. What this project adds is a complete and repeatable account of one failure: the same published weights, the same threshold, both hospitals, and the counted scores of every test picture. A reader can move the threshold on the site and see that no choice of threshold repairs the result. The network also runs in the browser in plain JavaScript, and its heatmap is an exact breakdown of the score.

## Related work

Kermany et al. published the X-rays of children used here for training [1]. MedMNIST v2 turned these and many other medical pictures into small standard sets with fixed splits [2]. A later release added larger picture sizes, among them the 64 pixel files used here [3]. Wang et al. published the NIH set and its labels, which were taken from report text by software [4].

CheXNet trained a much larger network on the NIH pictures and compared it with radiologists [5]. Zech et al. trained pneumonia networks at some hospitals, tested them at others, and found that results outside were often lower [6]. DeGrave et al. showed that networks for COVID-19 on X-rays relied on shortcuts in the pictures and not on signs of disease [7]. The present result agrees with that line of work, on a much smaller scale.

The heatmap is class activation mapping [8]. It needs a network that ends with an average over the picture and one linear layer.

## Data

| | First hospital | Second hospital |
|---|---|---|
| Set | PneumoniaMNIST, 64 pixels | ChestMNIST, 64 pixels |
| Made from | Kermany et al., Guangzhou | NIH ChestX-ray14 |
| Patients | Children aged one to five | Mostly adults, with some children |
| Training | 4,708 | not used |
| Validation | 524 | not used |
| Test | 624 (390 pneumonia, 234 normal) | 22,433 (242 pneumonia, 11,928 nothing found, 10,263 other findings) |
| Licence | CC BY 4.0 | CC BY 4.0 |

The splits are the ones of the dataset. About three quarters of the training pictures show pneumonia.

At the second hospital an X-ray counts as pneumonia when that label is set, whatever else is set. It counts as nothing found when none of the 14 labels is set, and as other findings in every remaining case. The labels came from report text and contain mistakes. Some patients have several X-rays in the set.

Whether one child has pictures in both the training and the validation part was not checked in this project.

## Method

**Network.** Four blocks, each with a 3 x 3 convolution, batch normalisation [9] and a ReLU, with 16, 32, 64 and 96 channels. The first three blocks end with a 2 x 2 maximum. Then come an average over the picture, dropout of 0.3 during training, and one linear output. After training each batch normalisation is folded into its convolution, so the browser needs only convolutions.

**Heatmap.** Let f_k(x, y) be the last feature maps (8 by 8), v_k the weights of the linear layer and b its constant. The map and the score are

```
M(x, y) = sum over k of v_k * f_k(x, y)
logit   = mean over (x, y) of M(x, y) + b
score   = 1 / (1 + exp(-logit))
```

The map is therefore not an explanation made afterwards. The score is exactly the average of the map plus a constant. It shows what the network used, which need not be where the disease is.

**Training.** Pictures are scaled by the mean (0.5717) and spread (0.1741) of the training set. The loss is binary cross entropy, with the pneumonia class weighted by the number of normal pictures divided by the number of pneumonia pictures. The optimiser is AdamW [10] with weight decay 0.001 and a one-cycle learning rate that peaks at 0.004. There are 14 passes with batches of 64 and seed 7.

**Variation.** Random turns of up to 0.175 radians, zoom of up to 12.5 percent, shifts of up to 5 percent of the picture width, contrast changes of up to 25 percent and brightness changes of up to 0.125.

**Choices.** The pass with the highest validation AUC is kept. The threshold is the value between 0.02 and 0.98 that gives the largest sum of sensitivity and specificity on the validation set. It came out at 0.105.

## Experiments

**Test 1.** The test set of the first hospital was scored once, at the end of training.

**Test 2.** All test pictures of the second hospital were scored by the browser version of the network with the threshold of 0.105. Nothing was tuned on them. The run is a GitHub workflow, so it can be started again.

Measures:

- Sensitivity: the share of pneumonia pictures at or above the threshold.
- Specificity: the share of normal pictures below it.
- AUC: the chance that a random pneumonia picture scores above a random other picture, where ties count half [11].

Ranges for shares are Wilson ranges at 95% [12]. The range of the second AUC comes from 2,000 bootstrap draws, in which both groups were drawn again with replacement. No range was recorded for the first AUC. The ranges for the first hospital below were computed for this report from the recorded counts with the same Wilson formula.

**Simple baseline.** An answer of "pneumonia" for every picture would be right for 390 of 624 test pictures, which is 62.5%. No other baseline was run, for example a rule on average brightness.

## Results

**First hospital, threshold 0.105**

| Measure | Result | 95% range |
|---|---|---|
| Sensitivity | 390 of 390, 100% | 99.0 to 100% |
| Specificity | 183 of 234, 78.2% | 72.5 to 83.0% |
| Accuracy | 573 of 624, 91.8% | 89.4 to 93.7% |
| AUC | 0.985 | not recorded |

The validation AUC was 0.997.

**Second hospital, same weights and same threshold**

| Measure | Result | 95% range |
|---|---|---|
| Pneumonia flagged | 167 of 242, 69.0% | 62.9 to 74.5% |
| Nothing found, flagged | 6,150 of 11,928, 51.6% | 50.7 to 52.5% |
| Other findings, flagged | 7,011 of 10,263, 68.3% | 67.4 to 69.2% |
| AUC, pneumonia against nothing found | 0.633 | 0.598 to 0.668 |
| AUC, pneumonia against other findings | 0.517 | not recorded |

**Other thresholds.** The counted scores in `model/scores.json` allow any threshold in steps of 0.005. The table shows the share of pictures flagged.

| Threshold | First: pneumonia | First: normal | Second: pneumonia | Second: nothing found |
|---|---|---|---|---|
| 0.105 | 100% | 21.8% | 69.0% | 51.6% |
| 0.25 | 98.2% | 15.0% | 59.5% | 40.0% |
| 0.50 | 96.9% | 8.5% | 50.4% | 29.7% |
| 0.75 | 92.3% | 5.1% | 39.3% | 21.0% |

![Every threshold at two hospitals, as the site shows it](pictures/threshold.png)

## Discussion

The first test alone would have suggested a strong tool. The second test removes that impression. At the published threshold the network flags half of the X-rays in which nothing was found, and misses three in ten pneumonia cases.

Other thresholds do not help. A higher one lowers the false alarms at the second hospital but loses pneumonia cases almost as fast. The fault is in the ranking of the pictures and not in the cut-off.

The AUC of 0.517 against other findings tells most about the cause. Pneumonia pictures and pictures with other findings get flagged equally often, 69.0% and 68.3%. The training set had only two kinds of picture, pneumonia and normal, so the network was never forced to tell pneumonia from other changes. "Unusual" was enough to score well.

The hospital is not the only thing that changed. Age, equipment, labelling method and the share of pneumonia all changed at once. This test cannot say which of them matters most.

At the first hospital the threshold was also not ideal. It was chosen on validation pictures where the network did better (AUC 0.997) than on the test pictures (0.985). A threshold of 0.50 would have cut the false alarms from 51 to 20 of 234, at the cost of 12 missed cases. That is seen only with hindsight on the test set, so it is an observation and not a recommended setting.

## Limits

- One training run with one seed. The change between runs was not measured.
- Pictures of 64 by 64 pixels lose fine detail. Larger pictures were not tried.
- The labels of the second hospital contain errors, so part of the drop may come from them.
- Several X-rays can belong to one patient, so the true ranges at the second hospital are wider than shown.
- The heatmaps were not compared with marked areas of disease.
- The network gives a score to any picture, even one that is not a chest X-ray.
- The score is not a probability of disease, and its calibration was not measured.
- No attempt was made to repair the drop, for example by training on both sources.

## Ethics and safe use

This network must not be used for a health decision. The second test shows why: outside its first source it is close to useless, while its output looks as confident as before. The site states this on the page, and shows the poor result as openly as the good one.

X-rays opened on the site are scored on the visitor's own device and are not uploaded. The training and test pictures are public research sets under CC BY 4.0. The six example pictures come from the first one.

## Reproducing this work

Check the published network with `npm test`. The tests compare the browser version with the recorded PyTorch scores on the six samples, and check that the counts, shares and AUC values agree with each other.

Train again (about ten minutes on a laptop without a graphics card):

```
pip install -r training/requirements.txt
python training/train.py pneumoniamnist_64.npz
```

Repeat the second test, with both files from Zenodo [3] in `training/data`:

```
python training/other_hospital.py
node training/other_hospital.mjs
```

The second test checks the MD5 sum of the large file. All settings of training are in `training/train.py`. The versions of NumPy and PyTorch are given only as lower limits, and the validation AUC of each pass is printed but was not saved, so a new training run can differ slightly.

## References

1. D. S. Kermany et al. Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning. Cell 172(5), 1122-1131.e9, 2018. https://doi.org/10.1016/j.cell.2018.02.010
2. J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister, B. Ni. MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data 10, 41, 2023. https://doi.org/10.1038/s41597-022-01721-8
3. J. Yang et al. MedMNIST+: 18x Standardized Datasets for 2D and 3D Biomedical Image Classification with Multiple Size Options. Zenodo, 2024. https://doi.org/10.5281/zenodo.10519652
4. X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, R. M. Summers. ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification and Localization of Common Thorax Diseases. CVPR 2017, 2097-2106. https://arxiv.org/abs/1705.02315
5. P. Rajpurkar et al. CheXNet: Radiologist-Level Pneumonia Detection on Chest X-Rays with Deep Learning. 2017. https://arxiv.org/abs/1711.05225
6. J. R. Zech, M. A. Badgeley, M. Liu, A. B. Costa, J. J. Titano, E. K. Oermann. Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. PLOS Medicine 15(11), e1002683, 2018. https://doi.org/10.1371/journal.pmed.1002683
7. A. J. DeGrave, J. D. Janizek, S.-I. Lee. AI for radiographic COVID-19 detection selects shortcuts over signal. Nature Machine Intelligence 3, 610-619, 2021. https://doi.org/10.1038/s42256-021-00338-7
8. B. Zhou, A. Khosla, A. Lapedriza, A. Oliva, A. Torralba. Learning Deep Features for Discriminative Localization. 2015. https://arxiv.org/abs/1512.04150
9. S. Ioffe, C. Szegedy. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. 2015. https://arxiv.org/abs/1502.03167
10. I. Loshchilov, F. Hutter. Decoupled Weight Decay Regularization. 2017. https://arxiv.org/abs/1711.05101
11. J. A. Hanley, B. J. McNeil. The meaning and use of the area under a receiver operating characteristic (ROC) curve. Radiology 143(1), 29-36, 1982. https://doi.org/10.1148/radiology.143.1.7063747
12. E. B. Wilson. Probable Inference, the Law of Succession, and Statistical Inference. Journal of the American Statistical Association 22(158), 209-212, 1927. https://doi.org/10.1080/01621459.1927.10502953
