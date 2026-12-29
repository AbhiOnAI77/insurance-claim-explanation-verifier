"""Evaluation runner for the 44-example Insurance Policy & EOB Faithfulness Suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from claim_explanation_verifier.core.config import PROJECT_ROOT, DetectorConfig
from claim_explanation_verifier.domain.engine import (
    ClaimVerificationEngine,
    ClaimVerificationRequest,
)
from claim_explanation_verifier.domain.triage_router import TriageBucket


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width bins."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def _bucket_rank(bucket: str) -> int:
    return {
        TriageBucket.AUTO_SEND.value: 0,
        TriageBucket.ADJUSTER_REVIEW.value: 1,
        TriageBucket.BLOCK_REWRITE.value: 2,
    }.get(bucket, 1)


def _subset_metrics(rows: List[Dict[str, Any]], threshold: float = 0.50) -> Dict[str, Any]:
    y_true = np.array([int(r["label"]) for r in rows], dtype=int)
    y_prob = np.array([float(r["calibrated_probability"]) for r in rows], dtype=float)
    y_pred_prob = (y_prob >= threshold).astype(int)
    y_pred_triage = np.array(
        [0 if r["triage_bucket"] == TriageBucket.AUTO_SEND.value else 1 for r in rows],
        dtype=int,
    )

    auc = (
        float(roc_auc_score(y_true, y_prob))
        if len(set(y_true.tolist())) > 1
        else float("nan")
    )

    halluc_rows = [r for r in rows if r["label"] == 1]
    auto_send_rows = [r for r in rows if r["triage_bucket"] == TriageBucket.AUTO_SEND.value]

    critical_catch_rate = (
        sum(
            1
            for r in halluc_rows
            if r["triage_bucket"]
            in (TriageBucket.BLOCK_REWRITE.value, TriageBucket.ADJUSTER_REVIEW.value)
        )
        / len(halluc_rows)
        if halluc_rows
        else 0.0
    )
    block_rate_on_halluc = (
        sum(1 for r in halluc_rows if r["triage_bucket"] == TriageBucket.BLOCK_REWRITE.value)
        / len(halluc_rows)
        if halluc_rows
        else 0.0
    )
    safe_auto_send_precision = (
        sum(1 for r in auto_send_rows if r["label"] == 0) / len(auto_send_rows)
        if auto_send_rows
        else 1.0
    )
    auto_send_coverage_faithful = (
        sum(1 for r in rows if r["label"] == 0 and r["triage_bucket"] == TriageBucket.AUTO_SEND.value)
        / max(1, sum(1 for r in rows if r["label"] == 0))
    )

    # Pairwise accuracy across matched faithful/hallucinated pairs
    pairs: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for r in rows:
        pid = r.get("pair_id")
        if pid:
            pairs.setdefault(pid, {})[int(r["label"])] = r
    complete_pairs = [p for p in pairs.values() if 0 in p and 1 in p]
    pairwise_prob_acc = (
        sum(
            1
            for p in complete_pairs
            if p[1]["calibrated_probability"] > p[0]["calibrated_probability"]
        )
        / len(complete_pairs)
        if complete_pairs
        else 0.0
    )
    pairwise_triage_acc = (
        sum(
            1
            for p in complete_pairs
            if _bucket_rank(p[1]["triage_bucket"]) > _bucket_rank(p[0]["triage_bucket"])
            or (
                _bucket_rank(p[1]["triage_bucket"]) == _bucket_rank(p[0]["triage_bucket"])
                and p[1]["calibrated_probability"] > p[0]["calibrated_probability"]
            )
        )
        / len(complete_pairs)
        if complete_pairs
        else 0.0
    )

    dist = {b.value: 0 for b in TriageBucket}
    for r in rows:
        dist[r["triage_bucket"]] += 1

    return {
        "n_examples": len(rows),
        "n_faithful": int(np.sum(y_true == 0)),
        "n_hallucinated": int(np.sum(y_true == 1)),
        "roc_auc": round(auc, 4) if auc == auc else None,
        "accuracy_at_0_50": round(float(accuracy_score(y_true, y_pred_prob)), 4),
        "precision_at_0_50": round(float(precision_score(y_true, y_pred_prob, zero_division=0)), 4),
        "recall_at_0_50": round(float(recall_score(y_true, y_pred_prob, zero_division=0)), 4),
        "f1_at_0_50": round(float(f1_score(y_true, y_pred_prob, zero_division=0)), 4),
        "triage_accuracy": round(float(accuracy_score(y_true, y_pred_triage)), 4),
        "triage_precision": round(float(precision_score(y_true, y_pred_triage, zero_division=0)), 4),
        "triage_recall": round(float(recall_score(y_true, y_pred_triage, zero_division=0)), 4),
        "triage_f1": round(float(f1_score(y_true, y_pred_triage, zero_division=0)), 4),
        "critical_error_catch_rate": round(critical_catch_rate, 4),
        "block_rate_on_hallucinated": round(block_rate_on_halluc, 4),
        "safe_auto_send_precision": round(safe_auto_send_precision, 4),
        "faithful_auto_send_rate": round(auto_send_coverage_faithful, 4),
        "ece": round(compute_ece(y_true, y_prob), 4),
        "pairwise_probability_accuracy": round(pairwise_prob_acc, 4),
        "pairwise_triage_accuracy": round(pairwise_triage_acc, 4),
        "triage_distribution": dist,
    }


def _render_markdown_summary(report: Dict[str, Any]) -> str:
    ov = report["overall"]
    lines = [
        "# Insurance Policy & EOB Faithfulness Evaluation Summary",
        "",
        f"- **Dataset:** `{report['dataset_path']}` ({ov['n_examples']} examples: {ov['n_faithful']} faithful, {ov['n_hallucinated']} hallucinated)",
        f"- **Backend Mode:** `{report['backend_mode']}`",
        f"- **Classifier Engine:** `{report['classifier_engine']}` (SHA-256 `{report['model_sha256'][:16]}...`)",
        "",
        "## Overall Metrics",
        "| Metric | Value |",
        "|---|---|",
        f"| ROC-AUC (calibrated probability) | **{ov['roc_auc']:.4f}** |",
        f"| Accuracy (@ 0.50 threshold) | {ov['accuracy_at_0_50']:.4f} |",
        f"| Precision (@ 0.50 threshold) | {ov['precision_at_0_50']:.4f} |",
        f"| Recall (@ 0.50 threshold) | {ov['recall_at_0_50']:.4f} |",
        f"| F1 (@ 0.50 threshold) | {ov['f1_at_0_50']:.4f} |",
        f"| End-to-End Triage Accuracy | **{ov['triage_accuracy']:.4f}** |",
        f"| End-to-End Triage F1 | **{ov['triage_f1']:.4f}** |",
        f"| Critical Error Catch Rate (`BLOCK_REWRITE` + `ADJUSTER_REVIEW`) | **{ov['critical_error_catch_rate']:.4f}** |",
        f"| Block Rate on Hallucinated Letters (`BLOCK_REWRITE`) | {ov['block_rate_on_hallucinated']:.4f} |",
        f"| Safe Auto-Send Precision (`label=0` among `AUTO_SEND`) | **{ov['safe_auto_send_precision']:.4f}** |",
        f"| Faithful Auto-Send Coverage | {ov['faithful_auto_send_rate']:.4f} |",
        f"| Expected Calibration Error (ECE) | {ov['ece']:.4f} |",
        f"| Pairwise Probability Accuracy (22 pairs) | **{ov['pairwise_probability_accuracy']:.4f}** |",
        f"| Pairwise Triage Accuracy (22 pairs) | **{ov['pairwise_triage_accuracy']:.4f}** |",
        "",
        "## Per-Line-of-Business Breakdown",
        "| Line of Business | N | ROC-AUC | Accuracy (@0.50) | Triage F1 | Critical Catch Rate | Safe Auto-Send Prec. | Pairwise Acc. |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for lob, m in report["by_line_of_business"].items():
        lines.append(
            f"| {lob.capitalize()} | {m['n_examples']} | {m['roc_auc']:.4f} | "
            f"{m['accuracy_at_0_50']:.4f} | {m['triage_f1']:.4f} | "
            f"{m['critical_error_catch_rate']:.4f} | {m['safe_auto_send_precision']:.4f} | "
            f"{m['pairwise_probability_accuracy']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Catch Rate by Error Category",
            "| Error Category | Count | Caught (`BLOCK` + `REVIEW`) | Blocked (`BLOCK_REWRITE`) | Mean Prob |",
            "|---|---|---|---|---|",
        ]
    )
    for cat, stats in report["by_error_category"].items():
        lines.append(
            f"| `{cat}` | {stats['count']} | {stats['caught_rate']:.4f} | "
            f"{stats['block_rate']:.4f} | {stats['mean_probability']:.4f} |"
        )

    return "\n".join(lines) + "\n"


def run_evaluation(
    dataset_path: Path | str | None = None,
    output_dir: Path | str | None = None,
    backend: str = "cpu",
    mode: str = "full",
    device: str = "cuda:0",
) -> Dict[str, Any]:
    ds_path = (
        Path(dataset_path)
        if dataset_path is not None
        else PROJECT_ROOT / "eval" / "insurance_eob_eval.jsonl"
    )
    out_dir = Path(output_dir) if output_dir is not None else ds_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in ds_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    engine = ClaimVerificationEngine(
        config=DetectorConfig(backend=backend, mode=mode, device=device)
    )

    per_example: List[Dict[str, Any]] = []
    for rec in records:
        res = engine.verify(
            ClaimVerificationRequest(
                letter_text=rec["letter_text"],
                policy_schedule=rec["policy_schedule"],
                exclusions=rec.get("exclusions", ""),
                adjuster_notes=rec.get("adjuster_notes", ""),
                claim_id=rec["claim_id"],
                policy_id=rec["policy_id"],
                line_of_business=rec["line_of_business"],
            )
        )
        per_example.append(
            {
                "id": rec["id"],
                "pair_id": rec["pair_id"],
                "line_of_business": rec["line_of_business"],
                "label": int(rec["label"]),
                "error_category": rec.get("error_category", "unknown"),
                "calibrated_probability": round(res.calibrated_probability, 4),
                "triage_bucket": res.triage.bucket.value,
                "override_triggered": res.triage.override_triggered,
                "finding_types": [f.finding_type.value for f in res.audit_report.findings],
                "latency_seconds": round(res.latency_seconds, 4),
            }
        )

    overall = _subset_metrics(per_example)
    by_lob: Dict[str, Any] = {}
    for lob in ("health", "auto", "travel"):
        subset = [r for r in per_example if r["line_of_business"] == lob]
        if subset:
            by_lob[lob] = _subset_metrics(subset)

    by_category: Dict[str, Any] = {}
    for cat in sorted({r["error_category"] for r in per_example}):
        subset = [r for r in per_example if r["error_category"] == cat]
        caught = sum(
            1 for r in subset if r["triage_bucket"] != TriageBucket.AUTO_SEND.value
        )
        blocked = sum(
            1 for r in subset if r["triage_bucket"] == TriageBucket.BLOCK_REWRITE.value
        )
        by_category[cat] = {
            "count": len(subset),
            "caught_rate": round(caught / len(subset), 4),
            "block_rate": round(blocked / len(subset), 4),
            "mean_probability": round(
                float(np.mean([r["calibrated_probability"] for r in subset])), 4
            ),
        }

    report: Dict[str, Any] = {
        "dataset_path": str(ds_path.name),
        "backend_mode": engine.extractor.backend_name,
        "classifier_engine": engine.classifier.runtime_engine,
        "model_sha256": engine.classifier.actual_sha256,
        "overall": overall,
        "by_line_of_business": by_lob,
        "by_error_category": by_category,
        "per_example": per_example,
    }

    report_json_path = out_dir / "insurance_eval_report.json"
    summary_md_path = out_dir / "insurance_eval_summary.md"
    report_json_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary_md_path.write_text(_render_markdown_summary(report), encoding="utf-8")
    engine.metrics_store.close()
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="claim-verifier-eval",
        description="Run Insurance Policy & EOB Faithfulness Evaluation Suite.",
    )
    parser.add_argument(
        "--dataset",
        default=str(PROJECT_ROOT / "eval" / "insurance_eob_eval.jsonl"),
        help="Path to evaluation JSONL dataset.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "eval"),
        help="Directory to write insurance_eval_report.json and insurance_eval_summary.md.",
    )
    parser.add_argument("--backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--mode", choices=("full", "fast"), default="full")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    report = run_evaluation(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        backend=args.backend,
        mode=args.mode,
        device=args.device,
    )
    ov = report["overall"]
    print(
        f"Insurance EOB Eval ({report['backend_mode']} | {report['classifier_engine']}): "
        f"N={ov['n_examples']} | ROC-AUC={ov['roc_auc']:.4f} | "
        f"Acc@0.50={ov['accuracy_at_0_50']:.4f} | F1@0.50={ov['f1_at_0_50']:.4f} | "
        f"CriticalCatch={ov['critical_error_catch_rate']:.4f} | "
        f"SafeAutoSendPrec={ov['safe_auto_send_precision']:.4f} | "
        f"PairwiseAcc={ov['pairwise_probability_accuracy']:.4f} | ECE={ov['ece']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
