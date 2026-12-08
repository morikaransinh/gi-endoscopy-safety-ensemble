# PLAN v3: Explainability (XAI) with ensemble Grad-CAM, measured

**Written:** 20 November 2026, before any XAI result was computed.

**Why:** Grad-CAM was the preferred explanation method. Showing heatmaps alone is not new: the endoExplain paper (2026) already measures Grad-CAM. So we (1) explain the **actual ensemble** we report, (2) show the heatmaps in the tool, and (3) **measure** whether the heatmaps can be trusted.

## 1. Ensemble Grad-CAM (method, fixed now)

- **Per member.** Grad-CAM (Selvaraju et al., ICCV 2017) is computed for the class the **ensemble** predicts.
  - **Target layers:**
    - ConvNeXt-T and ConvNeXtV2-T: the output of the last stage (`stages[-1]`).
    - EfficientNetV2-S: the final conv + BN + activation (`bn2`).
    - EVA02-S: the output of the last transformer block. The 576 patch tokens are reshaped to a 24×24 grid, and the CLS token is dropped.
  - **Score that is differentiated:** the member's own class logit. For the two balanced-head members (EfficientNetV2-S and EVA02-S), this is the logit of the RUS linear head, z = W·((f − μ)/σ) + b.
- **Map.** CAM = ReLU(Σₖ αₖ Aₖ), where αₖ is the spatial mean of the gradient. Each member's map is upsampled to 384×384 and min-max normalised to [0, 1].
- **Ensemble map.** The unweighted mean of the 4 member maps, with the same ¼ weights as the ensemble's probabilities.
- **Single view (no test-time augmentation)** for the heatmap, to keep it fast. Stated as a simplification.

## 2. In the tool

`predict_assistant.py --cam DIR` saves, for each image, a PNG with three panels:
- the preprocessed image
- the ensemble Grad-CAM overlay
- a text line with the prediction, AUTO or REFER, and the pathology flag

## 3. Measurements on the official TEST set (all 1,586 images; Kaggle GPU)

**Nothing in this section is tuned.** Every measurement only describes the heatmaps.

### a. Faithfulness: the deletion test

- **Procedure:** rank pixels by the ensemble CAM, then remove the top 0%, 10%, …, 90% of pixels by replacing them with the image's mean colour. At each step, record the ensemble probability (single view) of the originally predicted class.
- **Score:** deletion AUC is the mean over the 10 steps. **Lower is more faithful.**
- **Control:** the same procedure with a random pixel order (one fixed random permutation per image, seed 0).
- **Report:**
  - mean AUC for CAM order and for random order
  - the share of images where CAM < random
  - a Wilcoxon signed-rank test
- **Pre-registered success criterion:** CAM AUC < random AUC on ≥ 75% of images.

### b. Shortcut check: does the model look at non-tissue areas?

- **Dark region:** pixels of the preprocessed 384×384 image whose maximum RGB channel is below 20. This covers the black endoscope corners and our blacked-out ScopeGuide box.
- **Report:**
  - mean CAM energy share inside the dark region, against the mean area share
  - the ratio of energy to area. Below 1 means the model looks *away* from the dark region; above 1 means a possible shortcut.
  - the share of images whose CAM peak lies in the dark region
- **Not measured:** text overlays, because there is no reliable automatic way to locate them. Stated as a limitation.

### c. Agreement between members

- **Per image:** the mean pairwise Pearson correlation of the 4 member CAMs (6 pairs).
- **Report:**
  - the mean agreement
  - the agreement for correct vs wrong predictions
  - the AUROC of low agreement for detecting an error
- **Report only.** It is **not** used as a new refer rule, because that would need tuning on validation, and time is limited.

### d. Example gallery (fixed rule, no cherry-picking)

- For each of the 8 pathological classes, the **first 2 test images in split order**.
- Plus the **first 4 REFER cases** and the **first 4 wrong predictions** in split order.

## What we will claim

- Only what (a)–(c) show.
- Grad-CAM shows **where the model looked, not why**, and it is not proof that the model is right.
- There are **no lesion masks** for GastroVision, so we do **not** measure localisation accuracy.
