# Round 3 results: explainability (ensemble Grad-CAM), measured

**Date:** 20 November 2026
**Plan (written first):** `PLAN_v3_xai.md`
**Code:** `xai.py`, `analysis/xai_run_body.py`, a Kaggle GPU job (25.9 min)
**Data:** official GastroVision **test** split, all 1,586 images
**Raw numbers:** `results/xai/xai_summary.json`, `results/xai/xai_per_image.csv`
**Check:** in this job, the ensemble reproduced macro F1 **0.7379**, so these heatmaps explain the exact model we report.

## Method

- **Grad-CAM** (Selvaraju et al., ICCV 2017) is computed for each of the 4 models, all for the class the ensemble predicts:
  - ConvNeXt-T and ConvNeXtV2-T: last stage;
  - EfficientNetV2-S: final convolution;
  - EVA02-S: last transformer block, with tokens reshaped to a 24×24 grid.
- For the two balanced-head models, the gradient flows through the RUS head they actually use.
- **Ensemble map:** the 4 maps are normalised and averaged with ¼ weight each, matching the ensemble.

## Results

### a. Faithfulness: does the heatmap point at what the model actually uses? ✅ on average, ❌ against our per-image target

**Deletion test.** We remove the hottest pixels first and watch the model's confidence fall, and compare this with removing random pixels. A lower AUC means confidence falls faster, which means the heatmap is more faithful.

| | Mean deletion AUC (lower = more faithful) |
|---|---|
| Removing pixels in Grad-CAM order | **0.240** |
| Removing random pixels | 0.359 |

- The heatmap beats random removal on **66.5%** of images (Wilcoxon p = 4×10⁻⁶⁹).
- Split by outcome: 67.2% of correctly predicted images, 62.5% of wrongly predicted ones.
- **Our pre-registered target was ≥ 75% of images. It was NOT met.**

**Reading:** the heatmaps are clearly faithful **on average**, but for about 1 in 3 images they are no better than random. So a single heatmap should not be trusted on its own. This matches what the endoExplain paper (2026) reports for CAM methods.

### b. Shortcut check: does the model look at black borders or the masked overlay box? ✅ No

| | Value |
|---|---|
| Share of the image that is dark (black corners plus the masked ScopeGuide box) | 20.4% |
| Share of heatmap energy that falls on the dark area | **10.9%** |
| Energy ÷ area | **0.53**: the model looks **away** from non-tissue areas |
| Images whose heatmap peak is in the dark area | 3.3% |
| Images with more energy than area in the dark area | 5.1% |

**Reading:** we found no sign that the model relies on the black regions or the masked overlay box.

**Not measured:** text overlays (patient info and date). We have no reliable way to locate them automatically. In the gallery they are not highlighted, but that is only an observation, not a measurement.

### c. Do the 4 models look at the same place? Not really, and it doesn't predict errors

| | Value |
|---|---|
| Mean pairwise correlation of the 4 models' heatmaps | **0.31** (low) |
| Correctly predicted images | 0.30 |
| Wrongly predicted images | 0.33 |
| How well low agreement detects an error (AUROC) | **0.46**, i.e. no better than chance |

**Reading:**
- The 4 models often reach the same answer while looking at somewhat different regions.
- Heatmap agreement is **not** a useful extra "refer" signal. The *prediction* agreement from Round 1 is useful, and remains the one we use.
- **Caveat:** the ensemble heatmap is an average of fairly different maps.

### d. Gallery (fixed rule, no cherry-picking)

- **Location:** `results/xai/gallery/`, 23 images.
- **Selection rule:**
  - the first 2 test images of each of the 8 pathological classes;
  - the first 4 REFER cases;
  - the first 4 wrong predictions.
- **Order:** "first" means in the order of the official `test.csv`.
- **The gallery includes failures**:
  - e.g. both colorectal cancer examples were predicted as colon polyps;
  - both were correctly sent to a doctor (REFER), and both were flagged as possible pathology.
- **Good examples:**
  - polyp images where the heat sits on the polyp;
  - a cancer image where the heat sits on the lesion even though the class name is wrong.

## What we can and cannot say

| Can say | Cannot say |
|---|---|
| The heatmaps are faithful **on average** (deletion test, p < 10⁻⁶⁰) | That each individual heatmap is reliable (66.5%, below our 75% target) |
| The model does **not** rely on black borders or the masked overlay box | Anything about text overlays (not measured) |
| The heatmaps show where the model looked | That they show **why**, or that the model is right |
| | Whether the heat matches the actual lesion: GastroVision has **no lesion masks** |

## How to use it

```
python predict_assistant.py image.jpg --cam out_folder
```

This saves, for each image:
- the image next to its heatmap;
- the prediction;
- AUTO or REFER;
- the pathology flag.
