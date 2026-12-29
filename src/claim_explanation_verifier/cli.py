"""Batch CLI (`verify-claims-batch`) for auditing drafted EOB & claim denial letters."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

from claim_explanation_verifier.core.config import DetectorConfig
from claim_explanation_verifier.domain.engine import (
    ClaimVerificationEngine,
    ClaimVerificationRequest,
)
from claim_explanation_verifier.domain.triage_router import TriageBucket


def _load_records(input_path: Path) -> List[Dict[str, Any]]:
    suffix = input_path.suffix.lower()
    if suffix == ".jsonl":
        records: List[Dict[str, Any]] = []
        with open(input_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    if suffix == ".json":
        payload = json.loads(input_path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else payload.get("items", [])
    if suffix == ".csv":
        with open(input_path, "r", encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    raise ValueError(f"Unsupported input format '{suffix}'. Use .jsonl, .json, or .csv.")


def run_batch_verification(
    input_path: Path | str,
    output_dir: Path | str,
    backend: str = "cpu",
    mode: str = "full",
    export_format: str = "both",
    export_reports: bool = True,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    in_path = Path(input_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = _load_records(in_path)
    cfg = DetectorConfig(
        backend=backend,
        mode=mode,
        device=device,
        audit_db_path=out_dir / "triage_audit.sqlite3",
        audit_log_path=out_dir / "audit_events.jsonl",
    )
    engine = ClaimVerificationEngine(config=cfg)

    rows_summary: List[Dict[str, Any]] = []
    full_reports: List[Dict[str, Any]] = []
    reports_dir = out_dir / "appeal_defense_reports"
    if export_reports:
        reports_dir.mkdir(parents=True, exist_ok=True)

    for idx, rec in enumerate(records, start=1):
        claim_id = str(rec.get("claim_id") or rec.get("id") or f"CLM-{idx:04d}")
        req = ClaimVerificationRequest(
            letter_text=str(rec.get("letter_text") or rec.get("eob_letter") or rec.get("response") or ""),
            policy_schedule=str(rec.get("policy_schedule") or rec.get("policy") or rec.get("reference") or ""),
            exclusions=str(rec.get("exclusions") or ""),
            adjuster_notes=str(rec.get("adjuster_notes") or ""),
            claim_id=claim_id,
            policy_id=str(rec.get("policy_id") or f"POL-{idx:04d}"),
            line_of_business=str(rec.get("line_of_business") or rec.get("lob") or "health"),
            claimant_question=str(rec.get("claimant_question") or rec.get("question") or ""),
            correspondence_history=str(rec.get("correspondence_history") or rec.get("history") or ""),
        )
        res = engine.verify(req)
        summary_row = res.to_summary_dict()
        rows_summary.append(summary_row)
        full_reports.append(res.report.to_dict())

        if export_reports:
            safe_id = claim_id.replace("/", "_").replace(" ", "_")
            (reports_dir / f"{safe_id}_{res.verification_id}.md").write_text(
                res.report.to_markdown(), encoding="utf-8"
            )

    if export_format in ("jsonl", "both"):
        jsonl_path = out_dir / "triaged_claims.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as fh:
            for item in full_reports:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    if export_format in ("csv", "both"):
        csv_path = out_dir / "triaged_claims.csv"
        fieldnames = [
            "verification_id",
            "claim_id",
            "policy_id",
            "line_of_business",
            "triage_bucket",
            "calibrated_probability",
            "override_triggered",
            "finding_count",
            "finding_types",
            "verified_clauses",
            "phantom_clauses",
            "backend_mode",
            "latency_seconds",
        ]
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in rows_summary:
                flat = dict(r)
                flat["finding_types"] = ";".join(r["finding_types"])
                flat["verified_clauses"] = ";".join(r["verified_clauses"])
                flat["phantom_clauses"] = ";".join(r["phantom_clauses"])
                writer.writerow(flat)

    summary = engine.metrics_store.get_summary()
    (out_dir / "batch_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    engine.metrics_store.close()
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify-claims-batch",
        description="Batch verify drafted insurance EOB & denial letters against policy schedules.",
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input .jsonl, .json, or .csv batch file.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directory to write triaged CSV/JSONL, batch_summary.json, and Appeal-Defense reports.",
    )
    parser.add_argument(
        "--backend",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Signal extraction backend: cpu (deterministic proxy) or gpu (4-model HF pipeline).",
    )
    parser.add_argument(
        "--mode",
        choices=("full", "fast"),
        default="full",
        help="GPU execution mode: full (16 signals) or fast (encoder-only).",
    )
    parser.add_argument("--device", default="cuda:0", help="Torch device for GPU mode.")
    parser.add_argument(
        "--format",
        choices=("jsonl", "csv", "both"),
        default="both",
        help="Export format for triaged records.",
    )
    parser.add_argument(
        "--no-reports",
        action="store_true",
        help="Skip writing individual Markdown Appeal-Defense audit dossiers.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    summary = run_batch_verification(
        input_path=args.input,
        output_dir=args.output_dir,
        backend=args.backend,
        mode=args.mode,
        export_format=args.format,
        export_reports=not args.no_reports,
        device=args.device,
    )
    counts = summary["counts"]
    print(
        f"Verified {summary['total_verifications']} claim letters -> "
        f"{TriageBucket.AUTO_SEND.value}: {counts['AUTO_SEND']} | "
        f"{TriageBucket.ADJUSTER_REVIEW.value}: {counts['ADJUSTER_REVIEW']} | "
        f"{TriageBucket.BLOCK_REWRITE.value}: {counts['BLOCK_REWRITE']} "
        f"(overrides: {summary['override_count']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
