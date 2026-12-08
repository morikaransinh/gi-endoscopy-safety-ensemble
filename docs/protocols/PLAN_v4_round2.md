# PLAN v4, Round 2: seeds (stability) and HyperKvasir data (rare classes)

**Written:** 20 November 2026, before any Round 2 job was launched.
**Compute:** free Kaggle GPU notebooks, up to 4 jobs in parallel. One model per job, so 4 jobs run at a time.

## Why

From `docs/CAN_DO_DONE_CANNOT.md`, section 4b, two fixable items remain:

- **Reason 8, one seed.** All our numbers come from seed 42 only, so we cannot say how much they move by chance.
- **Reason 1, weak rare classes.** Adding real HyperKvasir images is the best real fix. We expect only a modest gain, about +0.01 to +0.03 macro F1 (reasons are in that file).

## Fixed recipe

Exactly as before (`training_code/PLAN.md`): same 4 models, same epochs, optimiser, loss, augmentation, heads, TTA and selection rules. **Only the seed or the training data changes.**

## Jobs (12 model runs, one model per Kaggle job)

| Experiment | Seed | Training data | Models |
|---|---|---|---|
| S7 | 7 | GastroVision official train (4,757 images) | convnext_t384, convnextv2_t384, effnetv2s384, eva02_s336 |
| S2024 | 2024 | GastroVision official train | same 4 |
| HK | 42 | GastroVision train **+ HyperKvasir extra** (rule below) | same 4 |

The existing seed-42 runs complete the seed set (42, 7, 2024).

## HyperKvasir extra-data rule (fixed now)

**Which classes get extra images:** only GastroVision classes that (a) also exist in HyperKvasir and (b) have **fewer than 150** GastroVision training images.

| GastroVision class | GV train images | HyperKvasir folders used |
|---|---|---|
| Barretts esophagus | 57 | barretts + barretts-short-segment (94) |
| Cecum | 68 | cecum (1,009) |
| Esophagitis | 64 | esophagitis-a + esophagitis-b-d (663) |
| Dyed-lifted-polyps | 85 | dyed-lifted-polyps (1,002) |
| Dyed-resection-margins | 147 | dyed-resection-margins (989) |
| Retroflex rectum | 40 | retroflex-rectum (391) |

**How many images:**
- At most **300 HyperKvasir images per class**, drawn at random with seed 42.
- The cap stops one hospital's images from swamping a class.

**Duplicates removed:** all **88 HyperKvasir images that match a GastroVision image** (cross-dataset duplicates from our earlier study) are excluded. This prevents leakage into the GastroVision validation and test sets, and removes the conflicting labels.

**Where the extra images go:**
- **Training only.**
- Validation and test remain the **official GastroVision** sets (1,587 / 1,586), so every comparison with the baseline stays fair.

**Class weights:** the class weights in the loss are recomputed from the new training counts. This is automatic in the code, the same as before.

**Preprocessing:** identical. The image is cropped, then the lower-left ScopeGuide box is blacked out, and HyperKvasir images also have this box.

## Analysis rules (fixed now; choices on validation only)

1. **Per run.** Choose weights (best or SWA) and head by **validation** macro F1, the same as before.
2. **Per seed.** The 4-model ensemble is the average of the 4 per-run choices.
3. **Seed results.** Report the **mean ± SD over seeds 42, 7 and 2024** of the test macro F1, accuracy and MCC:
   - for each single model,
   - and for the 4-model ensemble.

   This is the headline stability result.
4. **Seed ensemble (secondary).** Average all 12 seed runs (4 models × 3 seeds). We **claim** it only if its **validation** macro F1 beats the seed-42 ensemble's validation macro F1 by more than 0.005.
5. **HyperKvasir decision.** HK is "helpful" only if the HK ensemble's **validation** macro F1 is greater than the **mean + 2 × SD** of the three no-HK seed ensembles' validation macro F1.
   - Test results are reported either way.
   - We also report per-class test F1 for esophagitis, Barrett's and cecum against the no-HK mean ± SD.
   - **Caveat:** HK uses one seed only, for lack of time. We state this.
6. **Baseline comparison.** Compare against the DualEncoderNet re-run (0.738) and its printed numbers (0.721), using the mean ± SD.

## What we will not do

- Re-tune anything after seeing test results.
- Claim "HK helps" when the gain is inside seed noise.
