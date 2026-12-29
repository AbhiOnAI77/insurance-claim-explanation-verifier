"""Tests for AdjusterTriageRouter, AppealDefenseReport, StructuredAuditLogger, and TriageMetricsStore."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from claim_explanation_verifier.core.config import DetectorConfig
from claim_explanation_verifier.domain.citation_auditor import (
    AuditFinding,
    AuditFindingType,
    CitationAuditReport,
    FindingSeverity,
)
from claim_explanation_verifier.domain.engine import (
    ClaimVerificationEngine,
    ClaimVerificationRequest,
)
from claim_explanation_verifier.domain.triage_router import (
    AdjusterTriageRouter,
    TriageBucket,
)


class TestTriageRouterAndReports(unittest.TestCase):
    def setUp(self) -> None:
        self.router = AdjusterTriageRouter()

    def test_auto_send_low_prob_no_findings(self) -> None:
        dec = self.router.route(
            probability=0.12,
            audit_report=CitationAuditReport(),
            claims=[{"claim": "Grounded claim", "entailment": 0.96, "contradiction": 0.01, "judge_not_supported": 0.02}],
        )
        self.assertEqual(dec.bucket, TriageBucket.AUTO_SEND)
        self.assertFalse(dec.override_triggered)

    def test_adjuster_review_medium_prob(self) -> None:
        dec = self.router.route(
            probability=0.45,
            audit_report=CitationAuditReport(),
            claims=[{"claim": "Ambiguous rationale", "entailment": 0.55, "contradiction": 0.15, "judge_not_supported": 0.40}],
        )
        self.assertEqual(dec.bucket, TriageBucket.ADJUSTER_REVIEW)
        self.assertFalse(dec.override_triggered)

    def test_appeal_deadline_mismatch_prevents_auto_send(self) -> None:
        audit = CitationAuditReport(
            findings=[
                AuditFinding(
                    finding_type=AuditFindingType.APPEAL_DEADLINE_MISMATCH,
                    severity=FindingSeverity.WARNING,
                    letter_excerpt="appeal within 30 days",
                    policy_clause_id="Section 9.1",
                    policy_excerpt="180 days",
                    expected_value="180 days",
                    found_value="30 days",
                    explanation="Appeal window mismatch",
                )
            ]
        )
        dec = self.router.route(probability=0.10, audit_report=audit)
        self.assertEqual(dec.bucket, TriageBucket.ADJUSTER_REVIEW)

    def test_critical_overrides_force_block_rewrite_even_at_low_prob(self) -> None:
        for ftype in (
            AuditFindingType.PHANTOM_CLAUSE_CITATION,
            AuditFindingType.WAITING_PERIOD_MISMATCH,
            AuditFindingType.SUBLIMIT_OR_DEDUCTIBLE_MISMATCH,
            AuditFindingType.EXCLUSION_COVERAGE_CONFLICT,
        ):
            audit = CitationAuditReport(
                findings=[
                    AuditFinding(
                        finding_type=ftype,
                        severity=FindingSeverity.CRITICAL,
                        letter_excerpt="bad excerpt",
                        policy_clause_id="Section 3.1",
                        policy_excerpt="policy excerpt",
                        expected_value="expected",
                        found_value="found",
                        explanation=f"Detected {ftype.value}",
                    )
                ]
            )
            dec = self.router.route(probability=0.05, audit_report=audit)
            self.assertEqual(dec.bucket, TriageBucket.BLOCK_REWRITE)
            self.assertTrue(dec.override_triggered)
            self.assertTrue(any(ftype.value in r for r in dec.override_reasons))

    def test_high_probability_triggers_block_rewrite(self) -> None:
        dec = self.router.route(probability=0.78, audit_report=CitationAuditReport())
        self.assertEqual(dec.bucket, TriageBucket.BLOCK_REWRITE)
        self.assertFalse(dec.override_triggered)

    def test_end_to_end_appeal_defense_report_and_sqlite_store(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "audit.sqlite3"
            log_path = Path(tmp) / "events.jsonl"
            engine = ClaimVerificationEngine(
                config=DetectorConfig(
                    backend="cpu",
                    audit_db_path=db_path,
                    audit_log_path=log_path,
                )
            )
            res = engine.verify(
                ClaimVerificationRequest(
                    claim_id="CLM-TEST-99",
                    policy_id="HLT-TEST-01",
                    line_of_business="health",
                    policy_schedule=(
                        "Section 3.1 — Pre-Existing Conditions: Covered after a 24-month waiting period.\n"
                        "Section 9.1 — Appeals: Written appeals must be submitted within 180 days."
                    ),
                    adjuster_notes="Policy active 14 months. Denied under Section 3.1.",
                    letter_text=(
                        "Your claim is denied under Section 9.4 because pre-existing conditions require "
                        "a 36-month waiting period."
                    ),
                )
            )
            self.assertEqual(res.triage.bucket, TriageBucket.BLOCK_REWRITE)
            self.assertTrue(res.triage.override_triggered)

            md = res.report.to_markdown()
            self.assertIn("# Appeal-Defense Faithfulness Audit Report", md)
            self.assertIn("PHANTOM_CLAUSE_CITATION", md)
            self.assertIn("WAITING_PERIOD_MISMATCH", md)
            self.assertIn("Claims Adjuster Sign-Off", md)

            stored = engine.metrics_store.get_report(res.verification_id)
            self.assertIsNotNone(stored)
            self.assertEqual(stored["json"]["claim_id"], "CLM-TEST-99")

            summary = engine.metrics_store.get_summary()
            self.assertEqual(summary["total_verifications"], 1)
            self.assertEqual(summary["counts"]["BLOCK_REWRITE"], 1)

            log_lines = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(log_lines), 1)
            self.assertEqual(log_lines[0]["attributes"]["triage.bucket"], "BLOCK_REWRITE")
            engine.metrics_store.close()


if __name__ == "__main__":
    unittest.main()
