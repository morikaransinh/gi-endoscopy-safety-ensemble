# Baseline study: beat DualEncoderNet on GastroVision

Written 18 November 2026, **before any training run of this study**.

## Baseline (fixed)

Rao, Krishna, Gupta and Lee, *An EfficientNet-based hierarchical dual-encoder framework for multi-scale gastrointestinal disease detection*, Scientific Reports 16:28183 (2026), doi:10.1038/s41598-026-58233-3. The PDF, the full text and the authors' code are saved in `../baseline_paper/`.

| Metric on the GastroVision official test split (22 classes, 1,586 images) | Paper value |
|---|---|
| Macro F1 | 0.7211 |
| Macro precision / recall | 0.7214 / 0.7330 |
| Accuracy (= micro F1) | 0.8411 |
| MCC | 0.8191 |

**Paper protocol:**
- Official split from github.com/DebeshJha/GastroVision/Split: 4,757 train, 1,587 validation, 1,586 test.
- EfficientNet-B0 + B4 dual encoder with CBAM fusion, 320 px input, 60 epochs.
- Class-weighted cross-entropy (weights capped at 10) with label smoothing 0.1.
- MixUp α 0.1 on 50% of batches.
- AdamW (lr 5e-4, weight decay 0.01), cosine warm restarts, SWA from 75% of training.
- 4-view test-time augmentation. Final test on the SWA model.

**Notes on the baseline:**
- The paper's backbone and fusion ablations (Tables 9 and 10) are reported on test metrics, so its configuration may have been chosen partly on the test set.
- The official split is not duplicate-grouped. Our check found 13 near-duplicate groups crossing it, which affects 9 test images.

## Data (the same for every run)

- **Images:** GastroVision from Kaggle (orvile/gastrovision-gastrointestinal-disease-detection), matched to the official split CSVs by class and filename. All 7,930 match.
- **Splits:** the official train, validation and test split. **The test set is used only for reporting**, never for any choice.
- **Our preprocessing:** crop the black border. Apply our uniform corner patch over the ScopeGuide box area: rows from 61.7% of the height down, columns 0 to 39.5% of the width. This is the same relative box as in our dataset study.

## Runs

**R0. Reproduction of the baseline:** the authors' own script, unchanged in method. Changes are limited to data paths, saving predictions, and the folder name "valid". It uses the authors' preprocessing (plain resize, no patch). Purpose: check whether 0.721 reproduces on this hardware.

**R1–R4. Our models**, all with one fixed recipe:

| Run | Model (timm) | Input |
|---|---|---|
| R1 | convnext_tiny.in12k_ft_in1k_384 | 384 |
| R2 | convnextv2_tiny.fcmae_ft_in22k_in1k_384 | 384 |
| R3 | tf_efficientnetv2_s.in21k_ft_in1k | 384 |
| R4 | eva02_small_patch14_336.mim_in22k_ft_in1k | 336 |

**Recipe:**
- 40 epochs, batch 32, AdamW (weight decay 0.05).
- Learning rate 1.5e-4 for the convolutional networks and 5e-5 for EVA02. 2 warm-up epochs, then cosine decay.
- The baseline's loss: class-weighted cross-entropy, weights capped at 10, label smoothing 0.1.
- MixUp α 0.1 on 50% of batches.
- Augmentation: RandomResizedCrop (scale 0.7–1.0), horizontal and vertical flips, rotation ±45°, ColorJitter (0.2, 0.2, 0.1, 0.02).
- Mixed precision.
- Two candidate weights per model:
  - **best**: the epoch with the best validation macro F1.
  - **swa**: the uniform average of the weights from epoch 30 to 40, with BatchNorm statistics recomputed.
- Prediction: 4-view TTA (original, horizontal flip, vertical flip, rot90), as in the baseline.
- Decoupled last layer on frozen features: none, class_weight, ros, rus, hybrid, smote, smote_enn, plus the network's own end-to-end head.

## Decision rules (fixed now)

1. **Per model:** choose the weights (best or swa) and the head with the highest **validation** macro F1.
2. **Ensembles:** average the class probabilities of the per-model choices for every subset of 2 to 4 models from R1–R4.
3. **Final choice:** the configuration with the highest validation macro F1. If a single model is within 0.005 of the best ensemble, choose the single model.
4. **Report** test metrics for every configuration, but claim only the configuration chosen in rule 3.
5. **Success** means the chosen configuration's test macro F1 is above 0.7211. A bootstrap 95% CI is reported. We also report a leak-free score that excludes the 9 test images with a near-duplicate in train or validation.
6. **One seed (42).** Differences under about 0.02 are within noise and will be described that way.
