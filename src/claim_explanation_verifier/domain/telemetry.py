"""OpenTelemetry-style audit logging, Appeal-Defense Report generator, and SQLite triage store."""

from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from claim_explanation_verifier.core.config import SIGNAL_LABELS
from claim_explanation_verifier.domain.citation_auditor import CitationAuditReport
from claim_explanation_verifier.domain.policy_parser import IndexedPolicy
from claim_explanation_verifier.domain.triage_router import TriageBucket, TriageDecision


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class AppealDefenseReport:
    """Structured audit dossier for regulatory compliance & claim-appeal defense."""

    verification_id: str
    claim_id: str
    policy_id: str
    line_of_business: str
    created_at: str
    backend_mode: str
    model_sha256: str
    triage: TriageDecision
    letter_text: str
    audit_report: CitationAuditReport
    claims: List[Dict[str, Any]]
    contributions: List[Dict[str, Any]]
    signals: Dict[str, float]
    latency_seconds: float
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "report_schema": "insurance.appeal_defense.v1",
            "verification_id": self.verification_id,
            "claim_id": self.claim_id,
            "policy_id": self.policy_id,
            "line_of_business": self.line_of_business,
            "created_at": self.created_at,
            "backend_mode": self.backend_mode,
            "model_sha256": self.model_sha256,
            "latency_seconds": round(self.latency_seconds, 4),
            "triage": self.triage.to_dict(),
            "letter_text": self.letter_text,
            "clause_verifications": [c.to_dict() for c in self.audit_report.clause_checks],
            "audit_findings": [f.to_dict() for f in self.audit_report.findings],
            "atomic_claims": self.claims,
            "top_signal_contributions": self.contributions[:8],
            "signals": {
                k: (round(float(v), 4) if v == v else None)
                for k, v in self.signals.items()
            },
            "warnings": list(self.warnings),
            "adjuster_signoff": {
                "reviewer_name": None,
                "adjuster_license_id": None,
                "disposition": "PENDING_REVIEW"
                if self.triage.bucket != TriageBucket.AUTO_SEND
                else "AUTO_CLEARED",
                "reviewed_at": None,
                "compliance_notes": "",
            },
        }

    def to_markdown(self) -> str:
        bucket = self.triage.bucket.value
        badge = {
            "AUTO_SEND": "AUTO_SEND (Cleared for Automated Dispatch)",
            "ADJUSTER_REVIEW": "ADJUSTER_REVIEW (Queued for Human Claims Adjuster)",
            "BLOCK_REWRITE": "BLOCK_REWRITE (Blocked — Mandatory Rewrite Required)",
        }.get(bucket, bucket)

        lines: List[str] = [
            f"# Appeal-Defense Faithfulness Audit Report — `{self.claim_id}`",
            "",
            "## 1. Verification Metadata",
            "| Field | Value |",
            "|---|---|",
            f"| Verification ID | `{self.verification_id}` |",
            f"| Claim ID | `{self.claim_id}` |",
            f"| Policy ID | `{self.policy_id}` |",
            f"| Line of Business | `{self.line_of_business.upper()}` |",
            f"| Timestamp (UTC) | `{self.created_at}` |",
            f"| Verification Backend | `{self.backend_mode}` |",
            f"| Classifier SHA-256 | `{self.model_sha256[:16]}...` |",
            f"| Latency | `{self.latency_seconds:.3f} s` |",
            "",
            "## 2. Triage Disposition",
            f"- **Triage Bucket:** **{badge}**",
            f"- **Calibrated Hallucination Probability:** `{self.triage.calibrated_probability:.4f}`",
            f"- **Hard Safety Override Triggered:** `{'YES' if self.triage.override_triggered else 'NO'}`",
            f"- **Recommended Action:** {self.triage.recommended_action}",
            "",
            "### Decision Rationale",
        ]
        for reason in self.triage.reasons:
            lines.append(f"- {reason}")

        lines.extend(["", "## 3. Drafted EOB / Denial Letter", "", f"> {self.letter_text}", ""])

        lines.append("## 4. Cited Policy Clause Verification")
        if self.audit_report.clause_checks:
            lines.extend(
                [
                    "| Cited Clause | Status | Matched Policy Clause | Notes |",
                    "|---|---|---|---|",
                ]
            )
            for c in self.audit_report.clause_checks:
                lines.append(
                    f"| `{c.cited_id}` | **{c.status}** | {c.matched_clause_title or '—'} | {c.notes} |"
                )
        else:
            lines.append("_No explicit policy clause identifiers were cited in the drafted letter._")

        lines.extend(["", "## 5. Policy & Regulatory Audit Findings"])
        if self.audit_report.findings:
            lines.extend(
                [
                    "| Finding Type | Severity | Policy Clause | Expected | Found | Explanation |",
                    "|---|---|---|---|---|---|",
                ]
            )
            for f in self.audit_report.findings:
                lines.append(
                    f"| `{f.finding_type.value}` | **{f.severity.value}** | `{f.policy_clause_id}` | "
                    f"{f.expected_value} | {f.found_value} | {f.explanation} |"
                )
        else:
            lines.append("_Zero citation, waiting-period, sub-limit, deductible, appeal-deadline, or exclusion conflicts detected._")

        lines.extend(["", "## 6. Atomic Claim Faithfulness Matrix"])
        if self.claims:
            lines.extend(
                [
                    "| # | Atomic Claim | Grounded Clause | Entailment | Contradiction | Judge Doubt |",
                    "|---|---|---|---|---|---|",
                ]
            )
            for idx, cl in enumerate(self.claims, start=1):
                clause_ref = cl.get("matched_clause_id") or "—"
                lines.append(
                    f"| {idx} | {str(cl.get('claim', '')).replace('|', '/')} | `{clause_ref}` | "
                    f"{float(cl.get('entailment', 0.0)):.2f} | {float(cl.get('contradiction', 0.0)):.2f} | "
                    f"{float(cl.get('judge_not_supported', 0.0)):.2f} |"
                )
        else:
            lines.append("_No atomic claims extracted._")

        lines.extend(["", "## 7. Top Classifier Signal Contributions (Log-Odds)"])
        if self.contributions:
            lines.extend(["| Signal | Value | Log-Odds Effect |", "|---|---|---|"])
            for item in self.contributions[:6]:
                label = SIGNAL_LABELS.get(item["feature"], item["feature"])
                val = item["value"]
                val_str = f"{val:.3f}" if val is not None and val == val else "NaN"
                lines.append(f"| {label} | `{val_str}` | `{item['contribution']:+.3f}` |")

        if self.warnings:
            lines.extend(["", "## 8. Execution Notices"])
            for w in self.warnings:
                lines.append(f"- {w}")

        lines.extend(
            [
                "",
                "## 9. Claims Adjuster Sign-Off & Appeal-Defense Attestation",
                "| Field | Entry |",
                "|---|---|",
                "| Assigned Adjuster Name | ___________________________ |",
                "| Adjuster License / Employee ID | ___________________________ |",
                f"| Automated Disposition | `{bucket}` |",
                "| Final Human Disposition | `[ ] Approved`  `[ ] Rewritten`  `[ ] Escalated to Legal` |",
                "| Signature & Date (UTC) | ___________________________ |",
                "",
            ]
        )
        return "\n".join(lines)


class StructuredAuditLogger:
    """Emits OpenTelemetry-style structured JSON audit telemetry for every verification."""

    def __init__(
        self,
        log_path: Path | str | None = None,
        service_name: str = "claim-explanation-verifier",
    ) -> None:
        self.log_path = Path(log_path) if log_path is not None else None
        self.service_name = service_name
        self._logger = logging.getLogger("claim_explanation_verifier.audit")

    def log_verification(self, report: AppealDefenseReport) -> Dict[str, Any]:
        record = {
            "timestamp": report.created_at,
            "trace_id": uuid.uuid4().hex,
            "span_id": uuid.uuid4().hex[:16],
            "service.name": self.service_name,
            "span.name": "claims.eob.verify",
            "attributes": {
                "verification.id": report.verification_id,
                "claim.id": report.claim_id,
                "policy.id": report.policy_id,
                "insurance.line_of_business": report.line_of_business,
                "triage.bucket": report.triage.bucket.value,
                "triage.override_triggered": report.triage.override_triggered,
                "model.probability": round(report.triage.calibrated_probability, 4),
                "model.backend": report.backend_mode,
                "model.sha256": report.model_sha256[:16],
                "audit.finding_count": len(report.audit_report.findings),
                "audit.finding_types": [
                    f.finding_type.value for f in report.audit_report.findings
                ],
                "audit.phantom_clauses": report.audit_report.phantom_clause_ids,
                "latency.ms": round(report.latency_seconds * 1000.0, 2),
            },
        }
        payload = json.dumps(record, ensure_ascii=False)
        self._logger.info(payload)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(payload + "\n")
        return record


class TriageMetricsStore:
    """SQLite persistence for Appeal-Defense reports and live triage KPI aggregations."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = str(db_path) if db_path is not None else ":memory:"
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verifications (
                    verification_id TEXT PRIMARY KEY,
                    claim_id TEXT NOT NULL,
                    policy_id TEXT NOT NULL,
                    line_of_business TEXT NOT NULL,
                    triage_bucket TEXT NOT NULL,
                    probability REAL NOT NULL,
                    override_triggered INTEGER NOT NULL,
                    finding_types_json TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    report_markdown TEXT NOT NULL,
                    latency_seconds REAL NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def record(self, report: AppealDefenseReport) -> None:
        finding_types = [f.finding_type.value for f in report.audit_report.findings]
        with self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO verifications (
                    verification_id, claim_id, policy_id, line_of_business,
                    triage_bucket, probability, override_triggered,
                    finding_types_json, report_json, report_markdown,
                    latency_seconds, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report.verification_id,
                    report.claim_id,
                    report.policy_id,
                    report.line_of_business,
                    report.triage.bucket.value,
                    float(report.triage.calibrated_probability),
                    int(report.triage.override_triggered),
                    json.dumps(finding_types),
                    json.dumps(report.to_dict(), ensure_ascii=False),
                    report.to_markdown(),
                    float(report.latency_seconds),
                    report.created_at,
                ),
            )

    def get_report(self, verification_id: str) -> Optional[Dict[str, Any]]:
        row = self._conn.execute(
            "SELECT report_json, report_markdown FROM verifications WHERE verification_id = ?",
            (verification_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "json": json.loads(row["report_json"]),
            "markdown": row["report_markdown"],
        }

    def get_summary(self) -> Dict[str, Any]:
        rows = self._conn.execute(
            """
            SELECT triage_bucket, probability, override_triggered, finding_types_json,
                   line_of_business, latency_seconds
            FROM verifications
            """
        ).fetchall()

        total = len(rows)
        counts = {b.value: 0 for b in TriageBucket}
        failure_counts: Dict[str, int] = {}
        lob_counts: Dict[str, int] = {}
        override_count = 0
        prob_sum = 0.0
        lat_sum = 0.0

        for r in rows:
            bucket = r["triage_bucket"]
            counts[bucket] = counts.get(bucket, 0) + 1
            prob_sum += float(r["probability"])
            lat_sum += float(r["latency_seconds"])
            override_count += int(r["override_triggered"])
            lob = r["line_of_business"]
            lob_counts[lob] = lob_counts.get(lob, 0) + 1
            for ft in json.loads(r["finding_types_json"]):
                failure_counts[ft] = failure_counts.get(ft, 0) + 1

        rates = {
            k: round(v / total, 4) if total else 0.0
            for k, v in counts.items()
        }
        top_failures = [
            {"finding_type": k, "count": v}
            for k, v in sorted(failure_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]

        return {
            "total_verifications": total,
            "counts": counts,
            "rates": rates,
            "override_count": override_count,
            "mean_probability": round(prob_sum / total, 4) if total else 0.0,
            "mean_latency_seconds": round(lat_sum / total, 4) if total else 0.0,
            "by_line_of_business": lob_counts,
            "top_failure_types": top_failures,
        }

    def close(self) -> None:
        self._conn.close()
