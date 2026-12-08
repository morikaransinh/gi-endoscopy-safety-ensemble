# PLAN v2, Round 1: making the model safer and fairer to rare classes (no retraining)

**Written:** 20 November 2026, before any Round 1 result was computed.

**Time budget:** 8 hours in total, so Round 1 uses **only predictions we already saved**. Nothing is retrained.

## Why Round 1 exists

Our model cannot yet be used clinically. `docs/BASELINE_PAPER_PROBLEMS_WITH_PROOF.md`, section "Our own model", gives 9 reasons. Three of them can be improved inside this project:

- **Reason 1:** rare, serious classes are weak. Examples: resected polyps F1 0.32, esophagitis 0.37, Barrett's 0.52.
- **Reason 7:** the model always answers, even when unsure. There is no "refer to doctor".
- **Reason 8:** one seed only. This needs GPU retraining and does **not fit in 8 hours**, so it is postponed (see the end of this file).

Round 1 addresses reasons 1 and 7 without training anything.

## Inputs (fixed, already on disk)

- **Validation and test probabilities** of the 4 ensemble members, each in its chosen setting: `results/predictions/probs_*.npz`.
  - convnext_t384: swa, end_to_end
  - convnextv2_t384: best, end_to_end
  - effnetv2s384: swa, head_rus
  - eva02_s336: best, head_rus
- **Ensemble** = the mean of the 4 members' probabilities. This is the model we already reported.
- **Train class counts:** from `results/predictions/split_used.csv`, rows where split = train.
- **Split sizes:** validation 1,587 images, test 1,586 images, official GastroVision split.

## The hard rule

**Every threshold, temperature and setting below is chosen on VALIDATION only.** The test set is used once, at the end, to report results. A test result is never used to change a choice.

## Class groups, fixed now

**Pathological, 8 classes** (the same set the training code uses):
- Barretts esophagus
- Blood in lumen
- Colon diverticula
- Colon polyps
- Colorectal cancer
- Esophagitis
- Gastric polyps
- Mucosal inflammation large bowel

**Normal anatomy, 10 classes:**
- Cecum
- Duodenal bulb
- Gastroesophageal junction (normal z-line)
- Ileocecal valve
- Normal esophagus
- Normal mucosa and vascular pattern in the large bowel
- Normal stomach
- Pylorus
- Retroflex rectum
- Small bowel (terminal ileum)

**Procedure-related, 4 classes:**
- Accessory tools
- Dyed-lifted-polyps
- Dyed-resection-margins
- Resected polyps

## Steps and decision rules

### Step 1: Calibration, temperature scaling (for reason 7)

- **What:** make the confidence values honest. The calibrated probabilities are p_T ∝ p^(1/T).
- **How T is chosen:** the value that minimises validation negative log-likelihood, searched over T in [0.25, 4].
- **Report:** ECE with 15 equal-width bins, on validation and test, before and after scaling.
- **Accuracy is unchanged:** a single temperature cannot change the top class.

### Step 2: Logit adjustment for rare classes (for reason 1)

- **What:** give rare classes a boost. The decision score is log p_T(c) − τ·log π(c), where π is the train class frequency. This follows Menon et al., *Long-tail learning via logit adjustment*, ICLR 2021.
- **One parameter only:** τ. Per-class thresholds were rejected because some classes have only 6 validation images, which would overfit.
- **How τ is chosen:** search τ ∈ {0, 0.1, 0.2, …, 2.0} and pick the τ with the highest **validation macro F1**. If two values tie within 0.002, pick the smaller τ.
- **Report on test, for τ = 0 against the chosen τ:**
  - macro F1 (with a bootstrap 95% CI, 2,000 resamples)
  - macro recall, balanced accuracy, accuracy, MCC
  - per-class recall and F1
- **Success criterion:** the claim is "rare-class recall improved" only if **test macro recall rises and test macro F1 does not fall by more than 0.005**. Otherwise we report that it did not help.
- **Paired comparison:** a paired bootstrap of the macro F1 difference, τ against 0, on the same test images.

### Step 3: "Refer to doctor" by confidence (for reason 7)

- **Confidence:** the top calibrated probability, after the Step 2 adjustment, renormalised.
- **Operating point A:** the threshold is the **highest-coverage cut-off whose validation accuracy on accepted images is ≥ 95%**. Images below the threshold are referred to a doctor.
- **Operating point B:** a fixed 80% coverage, with the threshold set at the 20th percentile of validation confidence.
- **Report on test, at both points:**
  - coverage: the share of images answered automatically
  - accuracy and macro F1 on the accepted images
  - accuracy of the referred images, to show they really were the hard ones
  - the full risk–coverage table, and AURC

### Step 4: Ensemble disagreement (for reason 7)

- **Flag:** an image is flagged if the 4 members do not all give the same top class.
- **Report on test:**
  - the share of images flagged
  - accuracy on agreed images and on flagged images
- **Nothing is tuned** in this step.

### Step 5: Conformal prediction sets (for reason 7)

- **Method:** split conformal, LAC score s = 1 − p_T(true class).
- **Calibration set:** the validation set. **Caveat:** T was also fitted on validation. T is a single parameter, and we state the caveat.
- **Error levels:** α = 0.05 and α = 0.10.
- **Output:** each image gets the set of classes with p_T ≥ 1 − q̂.
- **Report on test:**
  - marginal coverage (target ≥ 95% and ≥ 90%)
  - average set size, and the share of images whose set has exactly one class
  - **per-class coverage**, which honestly shows whether rare classes are covered worse

### Step 6: Triage, "possible pathology, needs a doctor" (reasons 1 and 7)

- **Score:** the sum of calibrated probabilities over the 8 pathological classes.
- **Operating point "default":** the image is flagged if the top class is pathological.
- **Operating point "high-sensitivity":** the threshold is the **largest value giving ≥ 95% sensitivity for pathological images on validation**.
- **Report on test, at both points:**
  - sensitivity and specificity for "pathological"
  - per-pathology-class recall under the flag
  - the share of all images flagged

### Step 7: The combined assistant

`predict_assistant.py` applies Steps 1–6 to any image. For each image it outputs:
- the top class and its calibrated confidence
- the pathology flag
- AUTO or REFER
- the conformal set

All parameters (T, τ, thresholds, q̂) are saved in `model/assistant_config.json`.

**Check:** run the post-processing on the saved test probabilities, and confirm that its numbers match Steps 2–6.

## What we will claim, and what we will not

- **We will claim:** only what the test numbers show, at the pre-chosen operating points.
- **We will not claim:** clinical readiness. Reasons 3, 4, 5, 6 and 9 still stand.
- **We will not re-tune** after seeing the test results. If a step fails its criterion, we report the failure.

## Postponed (needs GPU time we don't have in 8 hours)

- **Reason 8:** 3 seeds per model, about 8–10 GPU hours.
- **Adding HyperKvasir images** for the shared rare classes: about 4–8 GPU hours.
