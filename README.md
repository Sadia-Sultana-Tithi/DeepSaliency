# DeepSaliency: Where Do Children with Autism Look?

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sadia-Sultana-Tithi/DeepSaliency/blob/main/saliency4asd_benchmark.ipynb)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-saliency-ee4c2c) ![Data](https://img.shields.io/badge/data-Saliency4ASD-orange)

Visual-attention (saliency) models predict where people look in an image. Almost all of them are trained on eye-tracking data from neurotypical adults. Children with **autism spectrum disorder (ASD)** are known to allocate attention differently, for example to faces and to social versus non-social content. This project asks three questions with real eye-tracking data:

1. **Do children with ASD look at natural images differently from typically developing (TD) children?**
2. **Do state-of-the-art saliency models predict ASD gaze as well as TD gaze?**
3. **Does training a model on ASD gaze close the gap?**

➡️ **[saliency4asd_benchmark.ipynb](saliency4asd_benchmark.ipynb)**: the full, executed analysis (data statistics, four models, evaluation and discussion).

---

## Data

[**Saliency4ASD**](https://doi.org/10.5281/zenodo.13960426) (Duan et al., ICME 2019 Grand Challenge) contains 300 natural images (from MIT1003), each viewed for 3 s by 14 children with ASD and 14 TD children aged 5–12, recorded with a Tobii T120 eye tracker. We use both the raw fixations (x, y, duration per child) and the 1°-Gaussian fixation density maps.

> The dataset's usage agreement forbids redistributing it, so the notebook downloads it from Zenodo at run time. This repository and the committed notebook contain **no stimulus images or individual fixation maps**, only aggregate statistics.

## Models

| Model | Idea | Trained on |
|---|---|---|
| Centre bias | average fixation map of the training images | Saliency4ASD (train) |
| **UNISAL** (Droste et al., ECCV 2020) | MobileNetV2 encoder, Bypass-RNN, domain-adaptive batch norm, learnt Gaussian priors. **Zero-shot**, official SALICON checkpoint | SALICON + video saliency datasets |
| **Transfer model** (this repo) | frozen ImageNet **EfficientNet-B0** features at 3 scales, a small decoder (≈ 90 k parameters) and a learnable mixture-of-Gaussians centre prior; loss KL + (1 − CC) | Saliency4ASD, **separately on TD and on ASD gaze** |
| **GazeGAN** (this repo, after Che et al. 2020) | U-Net generator with centre-surround (normal + dilated) connections, PatchGAN discriminator; loss LSGAN + KL + (1 − CC) | Saliency4ASD, TD and ASD gaze |
| *Other group's map* | the TD density map used to predict ASD fixations, and vice versa | – (reference) |

Every model is scored on the **same 60 held-out test images**, split by image with seed 42, against both TD and ASD gaze. Metrics follow the MIT/Tübingen benchmark definitions ([`saliency/metrics.py`](saliency/metrics.py)):
- **AUC-Judd, shuffled AUC, NSS and information gain** are scored against fixation *points*.
- **CC, KLD and SIM** are scored against density maps.

## Results

### 1. The two groups look differently

![Gaze statistics](figures/gaze_statistics.png)

| (300 images, paired Wilcoxon, all p < 10⁻¹⁹) | TD | ASD |
|---|---|---|
| Fixations per child in 3 s | 9.0 | 7.7 |
| Mean fixation duration | 324 ms | 260 ms |
| Spatial dispersion (entropy of the density map) | 15.77 bits | 16.06 bits |
| Mean distance from image centre (× diagonal) | 0.145 | 0.163 |

Children with ASD make **fewer, shorter fixations that are spread more widely and lie further from the centre**. Their gaze is also much **less consistent between children**: two random halves of the group correlate at CC 0.70, against 0.82 for TD (p ≈ 10⁻³⁹).

![Consistency](figures/consistency.png)

![Aggregate fixation maps](figures/aggregate_fixation_maps.png)

### 2. Model performance (60 test images)

| Model | NSS (TD) | NSS (ASD) | CC (TD) | CC (ASD) | sAUC (TD) | sAUC (ASD) |
|---|---|---|---|---|---|---|
| Centre bias | 1.34 | 1.07 | 0.64 | 0.60 | 0.52 | 0.52 |
| UNISAL, zero-shot | 2.00 | 1.66 | 0.76 | 0.73 | **0.70** | **0.67** |
| Transfer model, trained on TD | **2.08** | 1.62 | **0.83** | 0.77 | 0.68 | 0.64 |
| Transfer model, trained on ASD | 1.93 | **1.66** | 0.81 | **0.81** | 0.68 | 0.66 |
| GazeGAN, trained on TD | 1.45 | 1.18 | 0.67 | 0.63 | 0.58 | 0.57 |
| GazeGAN, trained on ASD | 1.36 | 1.14 | 0.64 | 0.62 | 0.58 | 0.57 |
| *Other group's fixation map* | *1.94* | *1.70* | *0.78* | *0.78* | *0.68* | *0.65* |

Bootstrap confidence intervals, AUC-Judd, KLD, SIM and information gain are in the notebook.

![Model scores](figures/model_scores.png)

![Cross-training](figures/cross_training.png)

## Discussion

- **ASD gaze is systematically harder to predict.** Every model, including one trained on ASD gaze, scores lower against ASD fixations (NSS gap 0.22–0.46, p < 0.001). Over all 300 images, zero-shot UNISAL does worse for ASD on 82 % of images, and the gap is largest where ASD gaze is most dispersed (r = 0.29).
- **Some of the gap cannot be learnt from the image alone.** Two halves of the ASD group agree with each other *less* than either agrees with TD children. Individual children with ASD look at different, idiosyncratic places, which no image-based model can predict. This sets a ceiling on any "ASD saliency model".
- **Training on ASD gaze helps with the *distribution*.** The ASD-trained transfer model raises CC on ASD gaze from 0.77 to 0.81, lowers KLD from 0.40 to 0.32, and removes the TD–ASD gap in CC entirely (p = 0.89). It learns that ASD attention is broader and less centred. Location metrics (NSS) improve only slightly (+0.04, n.s.).
- **With 210 training images, pretrained features beat architecture.** A small decoder on frozen ImageNet features outperforms zero-shot UNISAL and even the other group's real fixation map on NSS and CC. UNISAL keeps the best shuffled AUC, because the trained models absorb this dataset's strong centre bias, which sAUC deliberately does not reward. The GazeGAN generator trained from scratch over-fits after 2–4 epochs and barely beats the centre bias. Re-training it without the adversarial term or with a lower learning rate gives the same result (NSS ≈ 1.42 on TD), so the limitation is the data, not the GAN.
- **About the first version of this repository.** Its evaluation thresholded the 0–255 density maps at 0.5, which marks almost every pixel as "fixated". That is why every model scored AUC ≈ 0.5 and information gain was hugely negative. The rebuilt metrics use the actual fixation points, and they are unit-tested on synthetic perfect, random and inverted predictions. The old notebooks are kept in [`legacy/`](legacy/).

## Limitations

- There are 300 images and 60 test images, so the confidence intervals are wide.
- At most 14 children per group; some children with ASD looked away from the screen.
- All images come from MIT1003, which many published saliency models were trained on. We therefore use UNISAL's SALICON checkpoint, not its MIT1003-fine-tuned one.
- Metrics are computed at half resolution (longer side 512 px).
- The findings are group-level differences in attention, **not a diagnostic test** for individual children.

## How to run

**Colab:** click the badge and choose *Run all*. A CPU run takes about 15 minutes, and the dataset (319 MB) and UNISAL are downloaded automatically.

**Locally:**
```bash
git clone https://github.com/Sadia-Sultana-Tithi/DeepSaliency.git
cd DeepSaliency
pip install -r requirements.txt
jupyter notebook saliency4asd_benchmark.ipynb       # downloads the data on first run
```
Train only the GazeGAN generator from the command line:
```bash
python scripts/train_gazegan.py --data Saliency4ASD/TrainingData --target ASD --epochs 60 --base 32
```
If you already have the data, point the notebook to it with `export SALIENCY4ASD_DIR=/path/to/TrainingData`.

## Repository structure

```
saliency4asd_benchmark.ipynb   main analysis (executed, with outputs)
saliency/
    data.py                    loading images, density maps and raw fixations (per child)
    metrics.py                 AUC-Judd, AUC-Borji, sAUC, NSS, CC, KLD, SIM, information gain
    models.py                  transfer model, GazeGAN generator and discriminator, KL + CC loss
scripts/train_gazegan.py       command-line training and evaluation for GazeGAN
figures/                       figures used in this README (aggregate statistics only)
legacy/                        first attempts with UNISAL and DeepGaze IIE, kept for reference
```

## References

- H. Duan, G. Zhai, X. Min, Z. Che, Y. Fang, X. Yang, J. Gutiérrez, P. Le Callet. *A Dataset of Eye Movements for the Children with Autism Spectrum Disorder.* ACM MMSys 2019, pp. 255–260. Data: [doi:10.5281/zenodo.13960426](https://doi.org/10.5281/zenodo.13960426).
- R. Droste, J. Jiao, J. A. Noble. *Unified Image and Video Saliency Modeling.* ECCV 2020. Code: [rdroste/unisal](https://github.com/rdroste/unisal) (Apache-2.0).
- Z. Che, A. Borji, G. Zhai, X. Min, G. Guo, P. Le Callet. *How is Gaze Influenced by Image Transformations? Dataset and Model* (GazeGAN). IEEE TIP 29, 2020. arXiv:1905.06803.
- M. Tan, Q. Le. *EfficientNet.* ICML 2019.
- Z. Bylinskii, T. Judd, A. Oliva, A. Torralba, F. Durand. *What do different evaluation metrics tell us about saliency models?* IEEE TPAMI 41(3), 2019.
- T. Judd, K. Ehinger, F. Durand, A. Torralba. *Learning to predict where humans look.* ICCV 2009 (MIT1003).
