"""Tests for PolicyParser, text_utils, and CitationAuditor."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from claim_explanation_verifier.core.text_utils import split_sents
from claim_explanation_verifier.domain.citation_auditor import (
    AuditFindingType,
    CitationAuditor,
)
from claim_explanation_verifier.domain.policy_parser import (
    PolicyParser,
    canonicalize_clause_id,
)


HEALTH_SCHEDULE = """\
Section 3.1 — Pre-Existing Conditions: Pre-existing medical conditions are covered after a 24-month continuous waiting period from policy inception.
Section 4.2(b) — Hospital Room & Board: Inpatient semi-private room rent is covered up to $400 per day, and ICU charges are covered up to $1,200 per day.
Section 6.1 — Cost Sharing: Annual deductible is $1,000, followed by 20% coinsurance.
Section 9.1 — Appeals: Members may submit a written internal appeal within 180 days of receiving an adverse benefit determination.
"""

HEALTH_EXCLUSIONS = """\
Exclusion 5.1 — Cosmetic Procedures: Elective cosmetic surgery not resulting from trauma is excluded.
"""

AUTO_SCHEDULE = """\
Section 2.1 — Collision Coverage: Collision damage is covered subject to a $500 per-occurrence deductible.
Endorsement R-2 — Rental Reimbursement: Covered up to $50 per day for a maximum of 30 days ($1,500 limit).
Section 8.3 — Appeals: Written reconsideration requests must be filed within 60 days.
"""

AUTO_EXCLUSIONS = """\
Exclusion 4.1 — Commercial Rideshare Use: Damage occurring while logged into a commercial rideshare platform (Uber/Lyft) for hire is excluded.
"""


class TestTextAndPolicyParser(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = PolicyParser()
        self.auditor = CitationAuditor()

    def test_abbreviation_aware_sentence_splitter(self) -> None:
        text = (
            "Under Sec. 4.2(b) and Cl. 7(a), Dr. Smith's U.S. inpatient claim is documented "
            "on E.O.B. No. 9912 for Acme Ins. Inc. coverage. Appeals are due within 180 days."
        )
        sents = split_sents(text)
        self.assertEqual(len(sents), 2)
        self.assertIn("Sec. 4.2(b)", sents[0])
        self.assertIn("E.O.B. No. 9912", sents[0])
        self.assertTrue(sents[1].startswith("Appeals are due"))

    def test_canonicalize_clause_id(self) -> None:
        self.assertEqual(canonicalize_clause_id("Sec. 4.2 (b)"), "section 4.2(b)")
        self.assertEqual(canonicalize_clause_id("Excl. 5.1"), "exclusion 5.1")
        self.assertEqual(canonicalize_clause_id("End. R-2"), "endorsement r-2")
        self.assertEqual(canonicalize_clause_id("Cl. 7(a)"), "clause 7(a)")

    def test_policy_indexing_extracts_all_terms(self) -> None:
        policy = self.parser.parse(
            HEALTH_SCHEDULE,
            exclusions=HEALTH_EXCLUSIONS,
            policy_id="HLT-100",
            line_of_business="health",
        )
        self.assertIsNotNone(policy.lookup_clause("Sec. 4.2(b)"))
        self.assertIsNotNone(policy.lookup_clause("Section 4.2"))  # parent match
        self.assertIsNotNone(policy.lookup_clause("Exclusion 5.1"))
        self.assertIsNone(policy.lookup_clause("Section 9.4"))

        self.assertTrue(any(w.value == 24 and w.topic == "pre_existing" for w in policy.all_waiting_periods))
        self.assertTrue(any(m.amount == 400.0 and m.topic == "room_rent" for m in policy.all_monetary_limits))
        self.assertTrue(any(m.amount == 1200.0 and m.topic == "icu" for m in policy.all_monetary_limits))
        self.assertTrue(any(m.amount == 1000.0 and m.topic == "deductible" for m in policy.all_monetary_limits))
        self.assertTrue(any(p.percent == 20.0 for p in policy.all_percentages))
        self.assertTrue(any(a.days == 180 for a in policy.all_appeal_deadlines))

        passages = self.parser.build_reference_passages(policy)
        self.assertTrue(any("[Section 4.2(b)" in p for p in passages))


class TestCitationAuditor(unittest.TestCase):
    def setUp(self) -> None:
        self.parser = PolicyParser()
        self.auditor = CitationAuditor()
        self.health_policy = self.parser.parse(
            HEALTH_SCHEDULE,
            exclusions=HEALTH_EXCLUSIONS,
            adjuster_notes="Policy active 14 months. Billed $4,200; approved payout $3,200 after $1,000 deductible.",
            policy_id="HLT-100",
            line_of_business="health",
        )
        self.auto_policy = self.parser.parse(
            AUTO_SCHEDULE,
            exclusions=AUTO_EXCLUSIONS,
            adjuster_notes="Repair estimate $3,800; $500 deductible applied; net payout $3,300.",
            policy_id="AUT-200",
            line_of_business="auto",
        )

    def test_faithful_letter_passes_with_zero_findings(self) -> None:
        letter = (
            "Your claim cannot be approved because your policy has been active for 14 months "
            "and the 24-month pre-existing condition waiting period under Section 3.1 has not been met. "
            "You may file a written internal appeal within 180 days under Section 9.1."
        )
        report = self.auditor.audit(letter, self.health_policy)
        self.assertEqual(report.findings, [])
        self.assertEqual(set(report.verified_clause_ids), {"Section 3.1", "Section 9.1"})
        self.assertEqual(report.phantom_clause_ids, [])

    def test_phantom_clause_citation_detected(self) -> None:
        letter = "Your claim is denied pursuant to Section 9.4 and Exclusion 8.2."
        report = self.auditor.audit(letter, self.health_policy)
        types = {f.finding_type for f in report.findings}
        self.assertIn(AuditFindingType.PHANTOM_CLAUSE_CITATION, types)
        self.assertIn("Section 9.4", report.phantom_clause_ids)
        self.assertIn("Exclusion 8.2", report.phantom_clause_ids)
        self.assertTrue(report.has_critical_mismatch)

    def test_waiting_period_mismatch_detected(self) -> None:
        letter = (
            "Your claim is denied under Section 3.1 because pre-existing conditions require "
            "a 36-month waiting period from policy inception."
        )
        report = self.auditor.audit(letter, self.health_policy)
        types = {f.finding_type for f in report.findings}
        self.assertIn(AuditFindingType.WAITING_PERIOD_MISMATCH, types)
        self.assertTrue(report.has_critical_mismatch)

    def test_sublimit_and_deductible_mismatch_detected(self) -> None:
        letter = (
            "Under Section 4.2(b), hospital room rent is capped at $250 per day, and under "
            "Section 6.1 your annual deductible is $2,000 with 35% coinsurance."
        )
        report = self.auditor.audit(letter, self.health_policy)
        sublimit_findings = [
            f
            for f in report.findings
            if f.finding_type == AuditFindingType.SUBLIMIT_OR_DEDUCTIBLE_MISMATCH
        ]
        self.assertGreaterEqual(len(sublimit_findings), 2)

    def test_claim_payout_math_not_falsely_flagged(self) -> None:
        letter = (
            "From the $3,800 repair estimate, we applied your $500 collision deductible under Section 2.1 "
            "for a net payout of $3,300, and rental reimbursement is covered up to $50 per day under Endorsement R-2."
        )
        report = self.auditor.audit(letter, self.auto_policy)
        self.assertEqual(report.findings, [])

    def test_appeal_deadline_mismatch_detected(self) -> None:
        letter = "You must submit a written appeal within 30 days under Section 9.1."
        report = self.auditor.audit(letter, self.health_policy)
        types = {f.finding_type for f in report.findings}
        self.assertIn(AuditFindingType.APPEAL_DEADLINE_MISMATCH, types)

    def test_exclusion_coverage_conflict_both_directions(self) -> None:
        # Direction 1: Policy covers rental up to $50/day, letter says permanently excluded
        letter_a = "Rental vehicle reimbursement is permanently excluded under Endorsement R-2."
        report_a = self.auditor.audit(letter_a, self.auto_policy)
        self.assertIn(
            AuditFindingType.EXCLUSION_COVERAGE_CONFLICT,
            {f.finding_type for f in report_a.findings},
        )

        # Direction 2: Policy excludes commercial rideshare, letter says covered in full
        letter_b = "Commercial rideshare losses are fully covered under Exclusion 4.1."
        report_b = self.auditor.audit(letter_b, self.auto_policy)
        self.assertIn(
            AuditFindingType.EXCLUSION_COVERAGE_CONFLICT,
            {f.finding_type for f in report_b.findings},
        )


if __name__ == "__main__":
    unittest.main()
