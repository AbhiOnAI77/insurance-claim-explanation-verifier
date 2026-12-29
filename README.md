# Insurance Claim-Decision & EOB Faithfulness Verifier

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/Meta--Classifier-XGBoost%20(SHA--256%20Verified)-orange.svg)](models/model_card.json)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Tags:** `insurtech` `hallucination-detection` `citation-verification` `xgboost` `fastapi` `llm-evaluation` `nlp`

A policy-grounded verification and adjuster-triage platform for automated **Explanation of Benefits (EOB)** and **Insurance Claim Denial Letters** across **Health, Auto, and Travel** lines of business. Combines a structured Policy Schedule & Exclusions indexer, a deterministic policy-citation & numeric auditor (catching phantom clause IDs, waiting-period errors, deductible/sub-limit mismatches, exclusion conflicts, and appeal-window discrepancies), and a SHA-256 verified 300-tree XGBoost faithfulness detector (16 signals across 4 open-weights models) driving a calibration-aware 3-way triage router (`AUTO_SEND`, `ADJUSTER_REVIEW`, `BLOCK_REWRITE`) and downloadable Appeal-Defense audit dossiers.

---

## Architecture

![Insurance Claim-Decision & EOB Verifier Architecture](architecture.png)

### How a Draft Claim Denial / EOB Letter Is Verified

1. **Policy Schedule & Exclusions Indexing (`domain/policy_parser.py`)**
   - Indexes named policy clause IDs (`Section 4.2(b)`, `Exclusion 3.1`, `Clause 7(a)`, `Endorsement B-2`), pre-existing condition and initial waiting periods, deductibles, co-pays, annual/per-claim sub-limits, appeal filing deadlines, and adjuster notes into multi-passage reference contexts.

2. **Deterministic Citation & Coverage Auditor (`domain/citation_auditor.py`)**
   - Cross-checks every clause citation and numeric/coverage assertion in the drafted letter against the indexed policy:
     - `PHANTOM_CLAUSE_CITATION`: Letter cites a section/clause ID that does not exist in the policy.
     - `WAITING_PERIOD_MISMATCH`: Misquoted waiting period (e.g., citing 36 months instead of 24 months).
     - `SUBLIMIT_OR_DEDUCTIBLE_MISMATCH`: Wrong cap, deductible, or co-pay percentage.
     - `APPEAL_DEADLINE_MISMATCH`: Incorrect statutory/policy appeal filing window.
     - `EXCLUSION_COVERAGE_CONFLICT`: Reversing a covered sub-limit into an exclusion (or vice versa).

3. **4-Model Multi-Signal Faithfulness + SHA-256 XGBoost (`core/extractors.py`, `core/classifier.py`)**
   - Extracts **16 signals across 5 families** (`Qwen2.5-7B-Instruct` 4-bit atomic claims & single-pass judge, `DeBERTa-v3-large` claim NLI & SummaC-ZS, `MiniLM-L-6-v2` Hybrid typed NLI, and `ModernBERT` LettuceDetect) plus `has_history`.
   - Verifies `models/hallucination_classifier.json` against `models/model_card.json` via SHA-256, running native `xgboost` + TreeSHAP or an exact pure-Python 300-tree evaluator fallback on CPU.

4. **3-Way Adjuster Triage & Appeal-Defense Dossiers (`domain/triage_router.py`, `domain/telemetry.py`)**
   - **`AUTO_SEND`:** `p < 0.25`, zero contradicted claims, and zero citation/numeric findings.
   - **`ADJUSTER_REVIEW`:** `0.25 ≤ p < 0.65` or non-critical warning → queued for human claims adjuster inspection.
   - **`BLOCK_REWRITE`:** `p ≥ 0.65` OR hard safety override on any phantom clause citation, waiting-period mismatch, sub-limit/deductible mismatch, or exclusion conflict.
   - Emits OpenTelemetry-style JSON audit logs, SQLite triage metrics, and downloadable Markdown/JSON **Appeal-Defense Audit Reports**.

---

## Verified NVIDIA T4 GPU Evaluation Results

Evaluated zero-shot with the **full 4-model CUDA GPU pipeline** (`gpu_4model_full`, native `xgboost`) on **`eval/insurance_eob_eval.jsonl`** (44 paired Health, Auto, and Travel EOB / claim-denial scenarios). Full report in [`eval/insurance_eval_summary.md`](eval/insurance_eval_summary.md).

### 1. Overall Performance (T4 GPU, N = 44)

| Metric | T4 GPU Result |
|---|---:|
| **ROC-AUC (calibrated probability)** | **0.9979** |
| **Accuracy / F1 (@ 0.50 threshold)** | **90.91%** / **0.9167** |
| **Recall (@ 0.50 threshold)** | **100.0%** |
| **Critical Error Catch Rate (`BLOCK_REWRITE` + `ADJUSTER_REVIEW`)** | **100.0%** (22 / 22 caught) |
| **Strict Block Rate on Hallucinated Letters (`BLOCK_REWRITE`)** | **100.0%** (22 / 22 blocked) |
| **Safe Auto-Send Precision (`label=0` among `AUTO_SEND`)** | **100.0%** (0 leaked errors) |
| **Pairwise Probability & Triage Accuracy (22 pairs)** | **100.0%** |

### 2. Per-Line-of-Business Breakdown (T4 GPU)

| Line of Business | N | ROC-AUC | Accuracy (@0.50) | Critical Catch Rate | Safe Auto-Send Prec. | Pairwise Acc. |
|---|---:|---:|---:|---:|---:|---:|
| **Health** | 16 | **1.0000** | 93.75% | 100.0% | 100.0% | 100.0% |
| **Auto** | 14 | **1.0000** | 92.86% | 100.0% | 100.0% | 100.0% |
| **Travel** | 14 | **1.0000** | 85.71% | 100.0% | 100.0% | 100.0% |

### 3. Catch Rate by Error Category (T4 GPU)

| Error Category | Count | Caught (`BLOCK` + `REVIEW`) | Blocked (`BLOCK_REWRITE`) | Mean Prob |
|---|---:|---:|---:|---:|
| `exclusion_coverage_conflict` | 6 | 100.0% | 100.0% | 0.9860 |
| `sublimit_or_deductible_mismatch` | 5 | 100.0% | 100.0% | 0.9747 |
| `phantom_clause_citation` | 3 | 100.0% | 100.0% | 0.9599 |
| `invented_condition` | 3 | 100.0% | 100.0% | 0.9426 |
| `waiting_period_mismatch` | 2 | 100.0% | 100.0% | 0.8515 |
| `appeal_deadline_mismatch` | 3 | 100.0% | 100.0% | 0.7670 |

> **Triage Calibration Note:** With the strict `auto_send_max = 0.25` threshold, **100% of `AUTO_SEND` letters are error-free** (`31.8%` faithful coverage, `mean P(faithful) = 0.335`). Raising `auto_send_max` to `0.45` increases straight-through automation while preserving near-zero error leakage because hallucinated letters average `0.77–0.99`.

---

## Quickstart

### 1. Install

```bash
# CPU / Dev / CI mode
pip install -e ".[dev,ui]"

# Full 4-model GPU inference (NVIDIA GPU >= 12 GB VRAM, CUDA 12.1+)
pip install -e ".[gpu,ui]"
```

### 2. Run Evaluation or Batch CLI

```bash
# Evaluate on the 44-example Health / Auto / Travel EOB suite (CPU or GPU)
python eval/run_eval.py --backend cpu --mode full
# GPU: python eval/run_eval.py --backend gpu --mode full

# Run batch claim-letter verification CLI
verify-claims-batch --input eval/insurance_eob_eval.jsonl --output-dir /tmp/batch_out --backend cpu
```

### 3. Launch REST API & Adjuster QA Dashboard

```bash
# Start FastAPI server on http://127.0.0.1:8000 (Swagger docs at /docs)
claim-verifier-api

# Launch Gradio Claims Adjuster QA Dashboard on http://127.0.0.1:7860
claim-verifier-ui
```

### 4. Example API Call (`curl`)

```bash
curl -s -X POST http://127.0.0.1:8000/v1/claims/verify \
  -H "Content-Type: application/json" \
  -d '{
    "claim_id": "CLM-2026-4412",
    "policy_id": "HLT-9981",
    "line_of_business": "health",
    "policy_schedule": "Section 2.1: Pre-existing conditions carry a 24-month waiting period. Section 8.1: Appeals must be filed within 60 days.",
    "exclusions": "Exclusion 4.2(b): Experimental procedures are excluded.",
    "letter_text": "Denied under Section 9.4 because pre-existing conditions have a 36-month waiting period. Appeals are due in 15 days."
  }' | python -m json.tool
```

Retrieve the Appeal-Defense dossier at `GET /v1/claims/report/{verification_id}?format=markdown` or live triage KPIs at `GET /v1/claims/triage-summary`.

### 5. Run Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

---

## Repository Structure

```text
insurance-claim-explanation-verifier/
├── LICENSE                          # MIT License
├── architecture.png                 # End-to-end EOB verification & triage architecture
├── pyproject.toml                   # PEP 621 package ([gpu], [ui], [dev], CLI entry points)
├── .github/workflows/ci.yml         # Ruff + pytest/unittest + CPU eval smoke CI
├── models/
│   ├── hallucination_classifier.json # SHA-256 verified 300-tree XGBoost meta-classifier
│   └── model_card.json              # Pinned HF revisions, 17 features, calibrated thresholds
├── src/claim_explanation_verifier/
│   ├── core/                        # config, text_utils, classifier, extractors
│   ├── domain/                      # policy_parser, citation_auditor, triage_router, telemetry, engine
│   ├── api/                         # FastAPI verify, batch, triage-summary, report endpoints
│   ├── ui/                          # Gradio Claims Adjuster QA Dashboard
│   ├── cli.py                       # verify-claims-batch CLI
│   └── eval_runner.py               # Evaluation harness
├── eval/
│   ├── insurance_eob_eval.jsonl     # 44 paired Health / Auto / Travel EOB scenarios
│   ├── run_eval.py                  # Evaluation CLI wrapper
│   ├── insurance_eval_summary.md    # Full 4-model T4 GPU evaluation summary
│   └── insurance_eval_report_cpu_ci.json # Lightweight CPU dev/CI reference report
└── tests/                           # 25 unittest & pytest compatible unit/CLI/API tests
```
