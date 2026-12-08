# Baseline study results

Chosen by PLAN.md rule 3 (validation only): **convnext_t384 + convnextv2_t384 + effnetv2s384 + eva02_s336** (average of per-model choices)

| Metric (official test, 1,586 images) | DualEncoderNet paper | Reproduction of paper code | Ours before | **Ours now** |
|---|---|---|---|---|
| macro_f1 | 0.7211 | 0.7380 | 0.692 | **0.7383** |
| macro_precision | 0.7214 | 0.7297 | – | **0.7772** |
| macro_recall | 0.7330 | 0.7686 | – | **0.7273** |
| accuracy | 0.8411 | 0.8436 | 0.834 | **0.8594** |
| mcc | 0.8191 | 0.8268 | 0.815 | **0.8428** |

Test macro F1 95% CI: [0.6883, 0.7708]. Leak-free macro F1 (without the 9 test images that have a near-duplicate in train/validation): 0.7383.

## All candidates (sorted by validation macro F1)

| config | n_models | setting | val_macro_f1 | test_macro_f1 | test_macro_precision | test_macro_recall | test_accuracy | test_mcc | test_macro_f1_ci | test_macro_f1_leakfree |
|---|---|---|---|---|---|---|---|---|---|---|
| convnext_t384 + convnextv2_t384 + effnetv2s384 + eva02_s336 | 4 | average of per-model choices | 0.7395 | 0.7383 | 0.7772 | 0.7273 | 0.8594 | 0.8428 | [0.6883, 0.7708] | 0.7383 |
| convnext_t384 + effnetv2s384 + eva02_s336 | 3 | average of per-model choices | 0.7345 | 0.7263 | 0.7847 | 0.7126 | 0.8556 | 0.8385 | [0.677, 0.7615] | 0.7269 |
| convnext_t384 + convnextv2_t384 | 2 | average of per-model choices | 0.7229 | 0.7396 | 0.7408 | 0.7495 | 0.8449 | 0.8273 | [0.6949, 0.769] | 0.7394 |
| convnextv2_t384 + eva02_s336 | 2 | average of per-model choices | 0.7208 | 0.6709 | 0.7147 | 0.6632 | 0.8323 | 0.8124 | [0.6273, 0.7057] | 0.6713 |
| convnextv2_t384 + effnetv2s384 + eva02_s336 | 3 | average of per-model choices | 0.7179 | 0.7198 | 0.7715 | 0.7081 | 0.8493 | 0.8315 | [0.6721, 0.7528] | 0.7196 |
| convnext_t384 + eva02_s336 | 2 | average of per-model choices | 0.7176 | 0.6750 | 0.7244 | 0.6666 | 0.8354 | 0.8159 | [0.6315, 0.7119] | 0.6754 |
| convnext_t384 + convnextv2_t384 + eva02_s336 | 3 | average of per-model choices | 0.7134 | 0.7063 | 0.7324 | 0.7004 | 0.8436 | 0.8253 | [0.6598, 0.7403] | 0.7067 |
| effnetv2s384 + eva02_s336 | 2 | average of per-model choices | 0.7122 | 0.7057 | 0.7761 | 0.6868 | 0.8462 | 0.8278 | [0.6536, 0.7403] | 0.7061 |
| convnext_t384 | 1 | swa weights, end_to_end | 0.7093 | 0.7150 | 0.7268 | 0.7182 | 0.8411 | 0.8228 | [0.6696, 0.7491] | 0.7154 |
| eva02_s336 | 1 | best weights, head_rus | 0.7072 | 0.6689 | 0.7180 | 0.6574 | 0.8291 | 0.8087 | [0.6251, 0.7042] | 0.6692 |
| convnext_t384 + convnextv2_t384 + effnetv2s384 | 3 | average of per-model choices | 0.7062 | 0.7468 | 0.7799 | 0.7413 | 0.8531 | 0.8360 | [0.7016, 0.7795] | 0.7460 |
| convnextv2_t384 + effnetv2s384 | 2 | average of per-model choices | 0.7057 | 0.7181 | 0.7390 | 0.7141 | 0.8436 | 0.8255 | [0.6706, 0.7522] | 0.7172 |
| convnextv2_t384 | 1 | best weights, end_to_end | 0.7022 | 0.6972 | 0.6855 | 0.7268 | 0.8285 | 0.8095 | [0.6569, 0.7288] | 0.6962 |
| convnext_t384 + effnetv2s384 | 2 | average of per-model choices | 0.6995 | 0.7261 | 0.7561 | 0.7191 | 0.8474 | 0.8296 | [0.677, 0.7604] | 0.7259 |
| effnetv2s384 | 1 | swa weights, head_rus | 0.6841 | 0.7103 | 0.7404 | 0.7014 | 0.8392 | 0.8203 | [0.6641, 0.7438] | 0.7094 |

## Per-class F1 of the chosen configuration

| class | test_images | f1 |
|---|---|---|
| Accessory tools | 253 | 0.9530 |
| Barretts esophagus | 19 | 0.5160 |
| Blood in lumen | 34 | 0.9040 |
| Cecum | 23 | 0.4890 |
| Colon diverticula | 6 | 0.8000 |
| Colon polyps | 163 | 0.8770 |
| Colorectal cancer | 28 | 0.5420 |
| Duodenal bulb | 41 | 0.7860 |
| Dyed-lifted-polyps | 28 | 0.8420 |
| Dyed-resection-margins | 49 | 0.9260 |
| Esophagitis | 22 | 0.3680 |
| Gastric polyps | 13 | 0.6400 |
| Gastroesophageal_junction_normal z-line | 66 | 0.8280 |
| Ileocecal valve | 40 | 0.7950 |
| Mucosal inflammation large bowel | 6 | 0.5000 |
| Normal esophagus | 28 | 0.8200 |
| Normal mucosa and vascular pattern in the large bowel | 293 | 0.8740 |
| Normal stomach | 194 | 0.9110 |
| Pylorus | 78 | 0.9060 |
| Resected polyps | 19 | 0.3230 |
| Retroflex rectum | 14 | 0.7500 |
| Small bowel_terminal ileum | 169 | 0.8960 |

## Paired comparison with the reproduction (same 1,586 test images, 2,000 bootstrap resamples)

The authors' code, run by us, scores 0.7380 macro F1. Their paper reports 0.7211. Our chosen 4-model ensemble is compared with that run below (script: `paired_vs_repro.py`).

| Metric | Ours − reproduction | 95% CI of the difference | Share of resamples where ours is higher |
|---|---|---|---|
| Macro F1 | −0.002 | −0.043 to +0.037 | 48% (tie) |
| Accuracy | +0.016 | 0.000 to +0.031 | 97% |
| MCC | +0.016 | −0.002 to +0.033 | 96% |

Honest reading:
- On macro F1 (the paper's headline metric), the two are tied.
- On accuracy and MCC, ours is consistently higher, but only borderline: both confidence intervals reach zero.
- The best test score of any combination is 0.7468 (ConvNeXt + ConvNeXtV2 + EffNetV2). It was not chosen by validation, so we do not claim it.
