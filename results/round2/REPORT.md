# Round 2 results: 3 seeds + HyperKvasir data

Followed `PLAN_v4_round2.md` exactly (choices on validation only). Script: `analysis/round2.py`. Raw numbers: `results/round2/analysis/` (`all_runs.csv`, `summary.json`, `hk_per_class_test_f1.csv`).
Sanity check: the seed-42 per-model choices re-selected by the script match `results/decision.json`.

## Ensemble, test set

| System | Macro F1 | Accuracy | MCC | Val macro F1 |
|---|---|---|---|---|
| Seed 42 (main) | 0.7383 | 0.8594 | 0.8428 | 0.7395 |
| Seed 7 | 0.7393 | 0.8638 | 0.8476 | 0.7217 |
| Seed 2024 | 0.7091 | 0.8525 | 0.8349 | 0.7437 |
| **Mean ± SD (3 seeds)** | **0.7289 ± 0.0171** | **0.8586 ± 0.0057** | **0.8418 ± 0.0064** | 0.7350 ± 0.0117 |
| 12-run seed ensemble | 0.7317 | 0.8607 | 0.8442 | 0.7390 |
| Seed 42 + HyperKvasir | 0.7532 | 0.8512 | 0.8340 | 0.7448 |
| DualEncoderNet re-run | 0.7380 | 0.8436 | 0.8268 | — |
| DualEncoderNet printed | 0.7211 | 0.8411 | 0.8191 | — |

Single networks, test macro F1 mean ± SD: ConvNeXt-T 0.680 ± 0.031, ConvNeXtV2-T 0.710 ± 0.011, EfficientNetV2-S 0.700 ± 0.009, EVA02-S 0.697 ± 0.025.

## Decisions (pre-set rules)

- **Rule 4, 12-run ensemble:** validation 0.7390 is not > 0.7395 + 0.005, so it is **not claimed**.
- **Rule 5, HyperKvasir:** validation 0.7448 is not > 0.7350 + 2 × 0.0117 = 0.7584, so it is **not shown to help**. HK used one seed only.
- **Main system unchanged:** the seed-42 ensemble without extra data.

## HyperKvasir per-class test F1 (no-HK mean ± SD over 3 seeds → HK)

| Class | No HK | HK |
|---|---|---|
| Barrett's esophagus | 0.537 ± 0.023 | 0.684 |
| Cecum | 0.497 ± 0.036 | 0.491 |
| Esophagitis | 0.402 ± 0.035 | 0.519 |
| Dyed-lifted-polyps | 0.864 ± 0.019 | 0.875 |
| Dyed-resection-margins | 0.926 ± 0.000 | 0.935 |
| Retroflex rectum | 0.733 ± 0.018 | 0.788 |

## What this means

- **Macro F1 tie with the baseline holds:** 0.729 ± 0.017 vs 0.738. Seed 42 was near the top of the range.
- **Accuracy and MCC beat the baseline re-run in all 3 seeds.**
- **Validation is a noisy guide:** seed 2024 was best on validation and worst on test.
- **HyperKvasir data:** a test gain of about +0.02, matching the earlier arithmetic estimate. Barrett's and esophagitis improved clearly, cecum did not. Not confirmed by the validation rule, so it is not claimed.
