# Insurance Policy & EOB Faithfulness Evaluation Summary

- **Dataset:** `insurance_eob_eval.jsonl` (44 examples: 22 faithful, 22 hallucinated)
- **Backend Mode:** `gpu_4model_full`
- **Classifier Engine:** `xgboost` (SHA-256 `86c898ce30d64cb2...`)

## Overall Metrics
| Metric | Value |
|---|---|
| ROC-AUC (calibrated probability) | **0.9979** |
| Accuracy (@ 0.50 threshold) | 0.9091 |
| Precision (@ 0.50 threshold) | 0.8462 |
| Recall (@ 0.50 threshold) | 1.0000 |
| F1 (@ 0.50 threshold) | 0.9167 |
| End-to-End Triage Accuracy | **0.6591** |
| End-to-End Triage F1 | **0.7458** |
| Critical Error Catch Rate (`BLOCK_REWRITE` + `ADJUSTER_REVIEW`) | **1.0000** |
| Block Rate on Hallucinated Letters (`BLOCK_REWRITE`) | 1.0000 |
| Safe Auto-Send Precision (`label=0` among `AUTO_SEND`) | **1.0000** |
| Faithful Auto-Send Coverage | 0.3182 |
| Expected Calibration Error (ECE) | 0.1693 |
| Pairwise Probability Accuracy (22 pairs) | **1.0000** |
| Pairwise Triage Accuracy (22 pairs) | **1.0000** |

## Per-Line-of-Business Breakdown
| Line of Business | N | ROC-AUC | Accuracy (@0.50) | Triage F1 | Critical Catch Rate | Safe Auto-Send Prec. | Pairwise Acc. |
|---|---|---|---|---|---|---|---|
| Health | 16 | 1.0000 | 0.9375 | 0.7273 | 1.0000 | 1.0000 | 1.0000 |
| Auto | 14 | 1.0000 | 0.9286 | 0.7778 | 1.0000 | 1.0000 | 1.0000 |
| Travel | 14 | 1.0000 | 0.8571 | 0.7368 | 1.0000 | 1.0000 | 1.0000 |

## Catch Rate by Error Category
| Error Category | Count | Caught (`BLOCK` + `REVIEW`) | Blocked (`BLOCK_REWRITE`) | Mean Prob |
|---|---|---|---|---|
| `appeal_deadline_mismatch` | 3 | 1.0000 | 1.0000 | 0.7670 |
| `exclusion_coverage_conflict` | 6 | 1.0000 | 1.0000 | 0.9860 |
| `faithful` | 22 | 0.6818 | 0.1364 | 0.3352 |
| `invented_condition` | 3 | 1.0000 | 1.0000 | 0.9426 |
| `phantom_clause_citation` | 3 | 1.0000 | 1.0000 | 0.9599 |
| `sublimit_or_deductible_mismatch` | 5 | 1.0000 | 1.0000 | 0.9747 |
| `waiting_period_mismatch` | 2 | 1.0000 | 1.0000 | 0.8515 |
