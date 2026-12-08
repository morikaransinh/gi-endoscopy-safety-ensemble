# GI Endoscopy Classifier with a Safety Layer

A 22-class gastrointestinal endoscopy image classifier that matches a strong published baseline on GastroVision, and, unlike most published systems, knows when to hand an image back to a doctor.

![Python](https://img.shields.io/badge/Python-3.10-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C) ![timm](https://img.shields.io/badge/timm-1.0-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-demo-FF4B4B)

| Test set (1,586 images) | Result |
|---|---|
| Macro-F1 / Accuracy / MCC | **0.738 / 85.9% / 0.843** |
| Images answered automatically | **75.9%**, at **93.9%** accuracy |
| Disease images flagged for review | **95.2%** (27 of 28 colorectal cancers) |
| Calibration error (ECE) | 0.154 → **0.053** |

> Research prototype. It has not been clinically validated and is not a medical device.

---

## Why this exists

During an endoscopy, a doctor looks through many frames of mostly healthy tissue to find the few that matter. Small polyps, early inflammation and look-alike lesions are easy to miss, and a missed finding delays treatment.

Training a classifier for this is harder than it looks:

- **The data is badly imbalanced.** In GastroVision's training split the largest class has 880 images and the smallest has 17. A model can score well overall and still fail on the rare diseases.
- **Accuracy hides that failure.** This model is 85.9% accurate, yet its F1 on esophagitis is only 0.37. Macro-F1, which gives every class an equal vote, is the main metric here.
- **Ordinary classifiers always answer.** They return a class for every image, even when they are guessing, which is the wrong behaviour for a tool meant to support a doctor.

So the goal was two-fold: a classifier that is **competitive under a fair comparison**, and one that is **honest about its uncertainty**.

## How it works

![Pipeline](docs/figures/pipeline.png)

1. **Pre-processing.** Each image has its black border cropped and is resized to 384 × 384. The lower-left corner, where an on-screen ScopeGuide overlay appears in some images, is blacked out so the model cannot use it as a shortcut.
2. **Four networks × four views.** ConvNeXt-Tiny, ConvNeXtV2-Tiny, EfficientNetV2-S and EVA02-Small (a Vision Transformer) each see the original image plus three flipped or rotated copies. That gives 16 predictions per image.
3. **Soft voting.** The probabilities are averaged with equal weights. Each network's own vote is kept too, because disagreement is a useful warning sign.
4. **Safety layer.** All thresholds were fitted on the validation set:
   - **Calibration:** temperature scaling with T = 0.76, so "80% sure" means right about 80% of the time.
   - **Referral:** the model answers automatically only if confidence ≥ 0.79 *and* all four networks agree. Otherwise the image goes to a doctor.
   - **Disease flag:** if the eight disease-class probabilities sum to ≥ 0.08, the image is flagged for review. This is triage, not a diagnosis.
   - **Short list:** split-conformal prediction returns the classes that contain the true class about 90% of the time.
5. **Explanation.** An ensemble Grad-CAM heatmap shows where the model looked. It was *measured*, not just displayed (see below).

## Results

### Against the baseline

The baseline is **DualEncoderNet** (Rao et al., *Scientific Reports*, 2026). It was the only published method on the same 22 classes and official split that reported macro-F1 and released runnable code. Its authors' code was re-run unchanged, because the fair comparison is against what the code actually does, not the printed number.

| | Macro-F1 | Accuracy | MCC |
|---|---|---|---|
| DualEncoderNet, as published | 0.721 | 0.841 | 0.819 |
| DualEncoderNet, authors' code re-run | 0.738 | 0.844 | 0.827 |
| **This ensemble** | **0.738** | **0.859** | **0.843** |
| This ensemble, mean of 3 training seeds | 0.729 ± 0.017 | 0.859 ± 0.006 | 0.842 ± 0.006 |

**Reading this honestly:**
- **Macro-F1 is a tie.** In a paired bootstrap the ensemble was ahead in only 48% of resamples.
- **Accuracy and MCC are consistently higher.** The ensemble was ahead in 96–97% of resamples, in every one of the three training seeds.
- **The ensemble beats each of its own members.** The best single network reaches 0.715 macro-F1.

### Where it still struggles

Per class, the ensemble is better than the baseline on 14 classes and worse on 8, including colorectal cancer (F1 0.542 vs 0.694). The remaining errors are mostly look-alikes:

| True class | Most often predicted as | Share |
|---|---|---|
| Resected polyps | Accessory tools | 58% |
| Cecum | Normal colon mucosa | 52% |
| Colorectal cancer | Colon polyps | 43% |
| Esophagitis | Normal Z-line | 36% |

This is exactly why the disease flag matters. The model often names cancer wrongly, but the flag still catches 27 of the 28 cancer images.

<p align="center">
  <img src="docs/figures/per_class_f1.png" width="48%"/>
  <img src="docs/figures/coverage_accuracy.png" width="48%"/>
</p>

### Can the heatmaps be trusted?

Heatmaps can look convincing and still mislead, so every test image was checked:

| Test | Result |
|---|---|
| Deletion test: remove highlighted pixels vs random pixels | Area 0.240 vs 0.359, so faithful **on average** |
| Images where the heatmap beats random | 66.5%, **below the 75% target set in advance** |
| Heat falling on black borders and the masked corner | 10.9% of the heat on 20.4% of the image, so no shortcut found |
| Agreement between the four networks' heatmaps | Correlation 0.31; does not predict errors |

The verdict: useful supporting evidence, not a lesion outline. GastroVision has no lesion masks to check against.

<p align="center"><img src="docs/figures/gradcam_cancer.png" width="70%"/><br/><sub>Colorectal cancer that the model calls a polyp: the image is referred and flagged, and the heatmap sits on the lesion.</sub></p>

## Evaluation principles

Most problems found in the published work were in how models were evaluated, not in the models themselves. So:

- **Validation for every choice, test set used once.** This covers weights, output layers, which networks to combine, temperature, and every threshold.
- **Rules written down before each experiment.** See [`docs/protocols/`](docs/protocols). Two options that looked better on test (a 3-network ensemble at 0.747, logit adjustment at 0.750) were rejected because validation did not choose them.
- **Baseline re-run under identical conditions** instead of trusting printed numbers.
- **Uncertainty reported:**
  - bootstrap 95% intervals and a paired bootstrap against the baseline;
  - three training seeds;
  - a near-duplicate leakage check: removing the 9 affected test images leaves macro-F1 unchanged at 0.738.
- **Reproducibility check.** The packaged model was re-run on the raw test images and gave 0.7379 vs 0.7383, disagreeing on 1 of 1,586 images.

### What did not work

- **Logit adjustment did not help.** Validation picked τ = 0, meaning no adjustment.
- **No useful 95%-accuracy operating point exists.** Look-alike errors persist even at very high confidence.
- **The Grad-CAM per-image target (75%) was missed.**
- **Extra HyperKvasir data was not adopted.** It gave 0.753 on test, which is promising, but it failed the pre-set validation rule (0.745 < 0.758) and was run with one seed only.

## Quick start

```bash
git clone https://github.com/morikaransinh/gi-endoscopy-safety-ensemble.git
cd gi-endoscopy-safety-ensemble
pip install -r requirements.txt
```

**Web demo.** Upload images and get the prediction, the AUTO/REFER decision, the disease flag, the short list, each network's vote and Grad-CAM:

```bash
streamlit run app.py
```

**Command line:**

```bash
python predict_assistant.py path/to/image.jpg --cam cam_out
```

It runs on CPU at a few seconds per image. Best results come from GastroVision-style images; images from other cameras or the web tend to be referred, which is the intended behaviour.

## Repository layout

```
app.py                  Streamlit demo
predict.py              Ensemble: pre-processing, 4 networks × 4-view TTA
assistant.py            Safety layer: calibration, referral, disease flag, conformal sets
predict_assistant.py    Command-line tool (+ Grad-CAM with --cam)
xai.py                  Ensemble Grad-CAM, deletion test, shortcut and agreement checks
model/                  Trained weights (~188 MB) and configs
training_code/          Training recipe, baseline re-run, comparison scripts (run on Kaggle GPUs)
analysis/               Safety-layer fitting (round1.py), seed/HyperKvasir analysis (round2.py), XAI job
results/                Saved predictions and every reported number (JSON/CSV)
docs/protocols/         Experiment rules written before each run
docs/figures/           Figures used in this README
```

Every number in this README can be reproduced from the saved predictions without a GPU:

```bash
python analysis/round1.py    # calibration, referral, disease flag, conformal sets
python analysis/round2.py    # 3-seed stability and the HyperKvasir experiment
```

Training itself ran on free Kaggle GPU notebooks, at roughly 48–96 minutes per network.

## Training details

- **Recipe, same for all four networks:** 40 epochs, batch 32, AdamW (weight decay 0.05) with warm-up then cosine decay.
- **Imbalance and overfitting:** class-weighted cross-entropy (weights capped at 10), label smoothing 0.1, MixUp (α = 0.1) on half of the batches, random crops, flips, rotations and colour jitter.
- **Choosing each network's version:** two weight sets (best validation epoch, or SWA over epochs 31–40) times eight output layers (the original, or one retrained on rebalanced features, e.g. random undersampling) gives 16 candidates per network. Validation macro-F1 picked one per network.

## Limitations

- **Rare look-alike classes remain weak** as named predictions.
- **Patient-level leakage cannot be checked**, because neither dataset releases patient IDs.
- **Trained and tested on one dataset only.** It has not been tested on other hospitals' images, live video or with clinicians.
- **Real-time speed has not been measured.**

## Tech stack

Python · PyTorch · timm · scikit-learn · imbalanced-learn · NumPy · pandas · Streamlit · Kaggle GPU notebooks

## Data and credits

- **Dataset:** [GastroVision](https://github.com/DebeshJha/GastroVision) (Jha et al., 2023). It is not included here; download it from its source.
- **Baseline:** Rao et al., *An EfficientNet-based hierarchical dual-encoder framework for multi-scale gastrointestinal disease detection*, Scientific Reports 16, 28183 (2026).
- **Extra-data experiment:** HyperKvasir (Borgli et al., 2020).
- **Methods:**
  - temperature scaling (Guo et al., 2017);
  - conformal prediction (Angelopoulos & Bates, 2021);
  - Grad-CAM (Selvaraju et al., 2017);
  - decoupled classifier re-training (Kang et al., 2020).
