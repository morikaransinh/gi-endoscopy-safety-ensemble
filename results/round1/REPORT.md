# Round 1 results: a safety layer on top of the model (no retraining)

**Date:** 20 November 2026.
**Plan:** `PLAN_v2_round1.md`, written before any result was computed.
**Code:** `analysis/round1.py` (reproducible; run `python analysis/round1.py`).
**Raw numbers:** `results/round1/summary.json` and the CSV files in this folder.

**What was used for what:**
- **Choosing settings:** every threshold and setting was chosen on the **validation** split (1,587 images).
- **Reporting results:** every number below is on the **test** split (1,586 images), used once.

## Why we did this

Our model matches the 2026 baseline, but it is not safe to use (see `docs/BASELINE_PAPER_PROBLEMS_WITH_PROOF.md`, "Our own model"). Two of the problems can be fixed without retraining, within our 8-hour limit:
- **Reason 1:** the weak rare classes.
- **Reason 7:** the model always answers, even when it is unsure.

---

## Results, step by step

### Step 1. Calibration: confidence values now mean what they say ✅

| | Before | After (temperature T = 0.76) |
|---|---|---|
| Test ECE (calibration error, lower is better) | 0.154 | **0.053** |
| Test NLL | 0.690 | **0.604** |

**What this means:**
- Before, the model was **under-confident**. Averaging 4 models smooths the probabilities.
- Now, when it says "90% sure", it is right about 90% of the time.
- Accuracy is unchanged (a temperature never changes the top class).

### Step 2. Logit adjustment to favour rare classes ❌ (did not help, reported honestly)

- **Result:** validation chose **τ = 0**, which means *no adjustment*. Every τ > 0 lowered validation macro F1, so the test results are unchanged (macro F1 0.738).
- **Why:** our models were already trained with class-weighted loss and balanced (RUS) last layers. Adding a further rare-class boost over-corrects.
- **Honesty note:** the test set alone would have favoured τ = 0.2 (test macro F1 0.750), but **validation did not choose it, so we do not claim it**. This is exactly the test-set selection mistake we criticised in other papers.
- **Pre-registered success criterion:** **not met.** Rare-class F1 needs more real data (Round 2: HyperKvasir images), not a post-hoc trick.

### Step 3. "Refer to doctor" when not confident ✅ (partly)

- **Operating point A** (≥95% accuracy on accepted images): **not achievable.** On validation, accuracy on the most confident images never reaches 95% at any useful coverage. Even the most confident predictions include some errors (see "What the confident errors are" below). The pre-registered rule therefore accepts 0% of images, and we report that as a failure of the rule.
- **Operating point B** (answer the 80% most confident images, refer the rest):

| Test | Value |
|---|---|
| Images answered automatically | **78.6%** |
| Accuracy on those | **93.2%** (vs 85.9% on all images) |
| Macro F1 on those | **0.833** (vs 0.738) |
| Accuracy on the referred 21.4% | 59.4% (they really are the hard ones) |

### Step 4. The 4 models disagree → flag it ✅

| Test | Value |
|---|---|
| Images where the 4 models disagree | 22.4% (355 images) |
| Accuracy when all 4 agree | **93.1%** |
| Accuracy when they disagree | 61.1% |
| Share of all errors caught by this flag | **61.9%** |

### Step 5. Conformal "possible-diagnosis" lists ✅ (with a caveat on rare classes)

Instead of one answer, the model gives a short list of classes that contains the true class with a guaranteed probability.

| Target | Test coverage | Average list size | Lists with only 1 class |
|---|---|---|---|
| 90% | **92.0%** | **1.23 classes** | 80% |
| 95% | **95.5%** | 2.74 classes | 26% |

**Caveat:** the guarantee holds **on average over all images, not per class**. On test, at the 95% target, the rare and hard classes are covered less often:
- esophagitis 68%
- resected polyps 74%
- cecum 83%
- mucosal inflammation 83%
- colorectal cancer 86%

(See `step5_conformal_per_class.csv`.)

### Step 6. Triage: "possible pathology, doctor should look" ✅

The 8 pathological classes are: Barrett's, blood, diverticula, polyps (colon and gastric), colorectal cancer, esophagitis and mucosal inflammation.

| Test | Default (top class is pathological) | **High-sensitivity** (threshold chosen on validation for 95% sensitivity) |
|---|---|---|
| Sensitivity (pathological images flagged) | 85.9% | **95.2%** |
| Specificity (non-pathological images not flagged) | 98.1% | 78.6% |
| Pathological images missed (of 291) | 41 | **14** |
| Share of all images flagged | 17.3% | 34.9% |

Per class, under the high-sensitivity flag:

| Class | Share flagged for a doctor |
|---|---|
| Colorectal cancer | **27 of 28 (96%)** |
| Colon polyps | 98% |
| Blood, diverticula, mucosal inflammation | **100%** |
| Gastric polyps | 92% |
| Barrett's | 84% |
| Esophagitis | **73%** (still the weak point) |

For comparison, the 22-class model alone gets Barrett's right (F1 0.52) and esophagitis right (F1 0.37) much less often. Asking only "is something wrong here?" is far more reliable for these patients than asking for the exact name.

### Step 7. The combined tool `predict_assistant.py` ✅

- **Rule:** the tool answers automatically only if it is **confident (point B) AND all 4 models agree**. Otherwise it says **REFER TO DOCTOR**. It also always shows the pathology flag and the 90% list.
- **This rule was not in the original plan.** We added it after looking at **validation** numbers only (validation: 77.1% coverage, 92.0% accuracy). It is marked exploratory.

| Test | Value |
|---|---|
| Answered automatically | 75.9% |
| Accuracy on those | **93.9%** |
| Macro F1 on those | 0.816 |
| Referred to a doctor | 383 images (accuracy if it had answered: 61.1%) |
| Pathological images answered automatically AND wrongly | 14 |

**Checks:**
- The tool's code (`assistant.py`) reproduces every number above from the saved test predictions (`step7_assistant_check`: all true).
- A smoke test on a random-noise image correctly returned *REFER TO DOCTOR (low confidence, models disagree)*.

---

## What the confident errors are

On test, 85 images are wrong even though the model is confident. Most of them are **look-alike classes, not missed cancers**:

| True class | Predicted class | Count |
|---|---|---|
| Resected polyps | Accessory tools | 10 |
| Small bowel | Duodenal bulb | 5 |
| Cecum | Normal colon mucosa | 5 |
| Ileocecal valve | Normal colon mucosa | 4 |
| Esophagitis | Normal Z-line | 4 |

The last pair is the label ambiguity the HyperKvasir authors (2020) themselves describe.

## Bottom line

| Problem | Before Round 1 | After Round 1 |
|---|---|---|
| **Reason 7:** always answers | Yes | **Fixed (prototype level).** Confidence is calibrated. The tool refers about 24% of images to a doctor and is 93.9% accurate on the rest. It gives a 90% possible-diagnosis list. It flags 95% of pathological images. |
| **Reason 1:** weak rare classes | F1 0.32–0.52 | **Not fixed as classification.** Logit adjustment did not help. **Partly mitigated as triage:** 96% of colorectal cancers and 84% of Barrett's images are flagged for a doctor. |
| **Reason 8:** one seed | Yes | **Not addressed.** It needs GPU time (postponed to Round 2). |

**Claim we can make:**
"With a validation-tuned safety layer, the assistant handles about 3 out of 4 images automatically at 94% accuracy, refers the rest to a doctor, and flags 95% of pathological images for review. This is still a research prototype and not for clinical use."
