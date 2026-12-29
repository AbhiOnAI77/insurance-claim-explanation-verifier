"""Calibration-driven 3-way Adjuster Triage Router for EOB & denial letter QA."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Sequence

from claim_explanation_verifier.core.config import TriageThresholds
from claim_explanation_verifier.domain.citation_auditor import (
    CRITICAL_OVERRIDE_TYPES,
    AuditFindingType,
    CitationAuditReport,
)


class TriageBucket(str, Enum):
    AUTO_SEND = "AUTO_SEND"
    ADJUSTER_REVIEW = "ADJUSTER_REVIEW"
    BLOCK_REWRITE = "BLOCK_REWRITE"


@dataclass
class TriageDecision:
    bucket: TriageBucket
    calibrated_probability: float
    override_triggered: bool = False
    override_reasons: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    disputed_spans: List[Dict[str, Any]] = field(default_factory=list)
    recommended_action: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bucket": self.bucket.value,
            "calibrated_probability": round(self.calibrated_probability, 4),
            "override_triggered": self.override_triggered,
            "override_reasons": list(self.override_reasons),
            "reasons": list(self.reasons),
            "disputed_spans": list(self.disputed_spans),
            "recommended_action": self.recommended_action,
        }


class AdjusterTriageRouter:
    """Routes verified EOB/denial letters into AUTO_SEND, ADJUSTER_REVIEW, or BLOCK_REWRITE.

    Decision rules:
    1. `BLOCK_REWRITE`:
       - Calibrated hallucination probability >= `adjuster_review_max` (default 0.65), OR
       - Hard safety override on any critical citation/policy mismatch:
         `PHANTOM_CLAUSE_CITATION`, `WAITING_PERIOD_MISMATCH`,
         `SUBLIMIT_OR_DEDUCTIBLE_MISMATCH`, `EXCLUSION_COVERAGE_CONFLICT`.
    2. `ADJUSTER_REVIEW`:
       - `auto_send_max` (0.25) <= p < `adjuster_review_max` (0.65), OR
       - Non-critical regulatory finding (e.g. `APPEAL_DEADLINE_MISMATCH`), OR
       - Any atomic claim exhibits material NLI contradiction (>= `claim_contradiction_review_min`),
         OR unsupported/ambiguous coverage rationale.
    3. `AUTO_SEND`:
       - p < `auto_send_max` (0.25), zero contradicted claims, and zero audit mismatches.
    """

    def __init__(self, thresholds: TriageThresholds | None = None) -> None:
        self.thresholds = thresholds or TriageThresholds()

    def route(
        self,
        probability: float,
        audit_report: CitationAuditReport,
        claims: Sequence[Dict[str, Any]] | None = None,
        flagged_spans: Sequence[Any] | None = None,
        letter_text: str = "",
    ) -> TriageDecision:
        claims = list(claims or [])
        disputed_spans = self._collect_disputed_spans(audit_report, claims, flagged_spans, letter_text)

        critical_findings = [
            f for f in audit_report.findings if f.finding_type in CRITICAL_OVERRIDE_TYPES
        ]
        warning_findings = [
            f for f in audit_report.findings if f.finding_type not in CRITICAL_OVERRIDE_TYPES
        ]
        contradicted_claims = [
            c
            for c in claims
            if float(c.get("contradiction", 0.0)) >= self.thresholds.claim_contradiction_review_min
        ]
        unsupported_claims = [
            c
            for c in claims
            if float(c.get("judge_not_supported", 0.0)) >= 0.60
            and float(c.get("entailment", 1.0)) < 0.45
        ]

        reasons: List[str] = []
        override_reasons: List[str] = []
        override_triggered = False

        # Rule 1: Hard safety override or high calibrated probability -> BLOCK_REWRITE
        if critical_findings:
            override_triggered = True
            for f in critical_findings:
                msg = f"{f.finding_type.value}: {f.explanation}"
                override_reasons.append(msg)
                reasons.append(msg)

        if probability >= self.thresholds.adjuster_review_max:
            reasons.append(
                f"Calibrated hallucination probability {probability:.3f} >= "
                f"block threshold {self.thresholds.adjuster_review_max:.2f}."
            )

        if override_triggered or probability >= self.thresholds.adjuster_review_max:
            return TriageDecision(
                bucket=TriageBucket.BLOCK_REWRITE,
                calibrated_probability=probability,
                override_triggered=override_triggered,
                override_reasons=override_reasons,
                reasons=reasons,
                disputed_spans=disputed_spans,
                recommended_action=(
                    "Block automated dispatch. Rewrite the EOB/denial letter to resolve "
                    "critical policy citation/numeric mismatches or contradicted rationale, "
                    "then re-verify before sending to the policyholder."
                ),
            )

        # Rule 2: Medium probability, compliance warning, or contradicted/unsupported claims -> ADJUSTER_REVIEW
        if probability >= self.thresholds.auto_send_max:
            reasons.append(
                f"Calibrated hallucination probability {probability:.3f} falls in human "
                f"review band [{self.thresholds.auto_send_max:.2f}, "
                f"{self.thresholds.adjuster_review_max:.2f})."
            )
        for f in warning_findings:
            reasons.append(f"{f.finding_type.value}: {f.explanation}")
        if contradicted_claims:
            reasons.append(
                f"{len(contradicted_claims)} atomic claim(s) show NLI contradiction >= "
                f"{self.thresholds.claim_contradiction_review_min:.2f}."
            )
        if unsupported_claims and probability >= 0.15:
            reasons.append(
                f"{len(unsupported_claims)} atomic claim(s) appear unsupported by indexed policy clauses."
            )

        if reasons:
            return TriageDecision(
                bucket=TriageBucket.ADJUSTER_REVIEW,
                calibrated_probability=probability,
                override_triggered=False,
                override_reasons=[],
                reasons=reasons,
                disputed_spans=disputed_spans,
                recommended_action=(
                    "Queue for licensed claims adjuster review. Inspect highlighted disputed "
                    "spans and verify coverage rationale before approving dispatch."
                ),
            )

        # Rule 3: Safe AUTO_SEND
        return TriageDecision(
            bucket=TriageBucket.AUTO_SEND,
            calibrated_probability=probability,
            override_triggered=False,
            override_reasons=[],
            reasons=[
                f"Calibrated hallucination probability {probability:.3f} < "
                f"auto-send ceiling {self.thresholds.auto_send_max:.2f}, zero contradicted "
                "claims, and all policy citations and numeric terms verified."
            ],
            disputed_spans=[],
            recommended_action=(
                "Cleared for automated dispatch to policyholder with audit dossier attached."
            ),
        )

    @staticmethod
    def _collect_disputed_spans(
        audit_report: CitationAuditReport,
        claims: Sequence[Dict[str, Any]],
        flagged_spans: Sequence[Any] | None,
        letter_text: str,
    ) -> List[Dict[str, Any]]:
        spans: List[Dict[str, Any]] = []
        seen_texts: set[str] = set()

        for f in audit_report.findings:
            key = f"{f.finding_type.value}:{f.letter_excerpt[:80]}"
            if key in seen_texts:
                continue
            seen_texts.add(key)
            spans.append(
                {
                    "source": "citation_auditor",
                    "category": f.finding_type.value,
                    "severity": f.severity.value,
                    "text": f.letter_excerpt,
                    "start": f.span_start,
                    "end": f.span_end,
                    "reason": f.explanation,
                }
            )

        for c in claims:
            contra = float(c.get("contradiction", 0.0))
            judge = float(c.get("judge_not_supported", 0.0))
            if contra >= 0.40 or judge >= 0.60:
                excerpt = str(c.get("claim", ""))
                if excerpt and excerpt not in seen_texts:
                    seen_texts.add(excerpt)
                    start = letter_text.find(excerpt) if letter_text else -1
                    spans.append(
                        {
                            "source": "claim_nli",
                            "category": "CONTRADICTED_CLAIM" if contra >= 0.40 else "UNSUPPORTED_CLAIM",
                            "severity": "CRITICAL" if contra >= 0.55 else "WARNING",
                            "text": excerpt,
                            "start": start,
                            "end": start + len(excerpt) if start >= 0 else -1,
                            "reason": (
                                f"NLI contradiction={contra:.2f}, "
                                f"judge_not_supported={judge:.2f}"
                            ),
                        }
                    )

        for sp in flagged_spans or []:
            if isinstance(sp, (list, tuple)) and len(sp) >= 3:
                a, b, prob = int(sp[0]), int(sp[1]), float(sp[2])
                excerpt = letter_text[a:b] if letter_text and 0 <= a < b <= len(letter_text) else ""
                if excerpt and excerpt not in seen_texts:
                    seen_texts.add(excerpt)
                    spans.append(
                        {
                            "source": "token_detector",
                            "category": "FLAGGED_SPAN",
                            "severity": "WARNING",
                            "text": excerpt,
                            "start": a,
                            "end": b,
                            "reason": f"Token-level unsupported probability={prob:.2f}",
                        }
                    )
        return spans
