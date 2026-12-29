"""Policy clause citation, waiting-period, numeric limit, appeal-deadline & exclusion auditor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set, Tuple

from claim_explanation_verifier.core.text_utils import split_sents
from claim_explanation_verifier.domain.policy_parser import (
    CLAUSE_ID_PATTERN,
    IndexedPolicy,
    PolicyClause,
    _DURATION_PATTERN,
    _MONEY_PATTERN,
    _PERCENT_PATTERN,
    canonicalize_clause_id,
    detect_topics,
    display_clause_id,
    durations_match,
    normalize_duration_to_days,
)


class FindingSeverity(str, Enum):
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    INFO = "INFO"


class AuditFindingType(str, Enum):
    PHANTOM_CLAUSE_CITATION = "PHANTOM_CLAUSE_CITATION"
    WAITING_PERIOD_MISMATCH = "WAITING_PERIOD_MISMATCH"
    SUBLIMIT_OR_DEDUCTIBLE_MISMATCH = "SUBLIMIT_OR_DEDUCTIBLE_MISMATCH"
    APPEAL_DEADLINE_MISMATCH = "APPEAL_DEADLINE_MISMATCH"
    EXCLUSION_COVERAGE_CONFLICT = "EXCLUSION_COVERAGE_CONFLICT"


CRITICAL_OVERRIDE_TYPES: Set[AuditFindingType] = {
    AuditFindingType.PHANTOM_CLAUSE_CITATION,
    AuditFindingType.WAITING_PERIOD_MISMATCH,
    AuditFindingType.SUBLIMIT_OR_DEDUCTIBLE_MISMATCH,
    AuditFindingType.EXCLUSION_COVERAGE_CONFLICT,
}


@dataclass
class AuditFinding:
    finding_type: AuditFindingType
    severity: FindingSeverity
    letter_excerpt: str
    policy_clause_id: str
    policy_excerpt: str
    expected_value: str
    found_value: str
    explanation: str
    span_start: int = -1
    span_end: int = -1

    def to_dict(self) -> Dict[str, object]:
        return {
            "finding_type": self.finding_type.value,
            "severity": self.severity.value,
            "letter_excerpt": self.letter_excerpt,
            "policy_clause_id": self.policy_clause_id,
            "policy_excerpt": self.policy_excerpt,
            "expected_value": self.expected_value,
            "found_value": self.found_value,
            "explanation": self.explanation,
        }


@dataclass
class ClauseVerificationEntry:
    cited_id: str
    canonical_id: str
    status: str  # "VERIFIED" | "PHANTOM" | "CONFLICT"
    matched_clause_title: str = ""
    notes: str = ""

    def to_dict(self) -> Dict[str, str]:
        return {
            "cited_id": self.cited_id,
            "canonical_id": self.canonical_id,
            "status": self.status,
            "matched_clause_title": self.matched_clause_title,
            "notes": self.notes,
        }


@dataclass
class CitationAuditReport:
    findings: List[AuditFinding] = field(default_factory=list)
    clause_checks: List[ClauseVerificationEntry] = field(default_factory=list)

    @property
    def has_critical_mismatch(self) -> bool:
        return any(f.finding_type in CRITICAL_OVERRIDE_TYPES for f in self.findings)

    @property
    def has_any_mismatch(self) -> bool:
        return bool(self.findings)

    @property
    def critical_finding_types(self) -> List[str]:
        seen: List[str] = []
        for f in self.findings:
            if f.finding_type in CRITICAL_OVERRIDE_TYPES and f.finding_type.value not in seen:
                seen.append(f.finding_type.value)
        return seen

    @property
    def verified_clause_ids(self) -> List[str]:
        return [c.cited_id for c in self.clause_checks if c.status == "VERIFIED"]

    @property
    def phantom_clause_ids(self) -> List[str]:
        return [c.cited_id for c in self.clause_checks if c.status == "PHANTOM"]


# Patterns distinguishing claimant history/elapsed time from policy waiting-period rules
_TENURE_EXCLUSION_RE = re.compile(
    r"\b(active\s+for|in\s+force\s+for|enrolled\s+for|held\s+for|only\s+been|"
    r"elapsed|was\s+delayed\s+(?:only\s+)?\d|delayed\s+for\s+only|had\s+your\s+policy\s+for|"
    r"diagnosed\s+\d|purchased\s+\d|policy\s+age\s+of|duration\s+of\s+only)\b",
    re.IGNORECASE,
)
_WAIT_RULE_RE = re.compile(
    r"\b(waiting\s+period|wait\s+period|wait\s+of|must\s+wait|elimination\s+period|"
    r"requires?\s+(?:a\s+)?(?:minimum\s+)?(?:\d+|at\s+least)|minimum\s+delay|"
    r"delay\s+of\s+at\s+least|delayed\s+(?:at\s+least|more\s+than|over)|"
    r"consecutive\s+hours|cooling|subject\s+to\s+a\s+\d)\b",
    re.IGNORECASE,
)
_CLAIM_AMOUNT_CUE_RE = re.compile(
    r"\b(billed|charged|submitted|invoiced|total\s+bill|hospital\s+bill|repair\s+estimate|"
    r"approved\s+(?:amount|payout|payment|benefit)|issuing\s+(?:a\s+)?(?:check|payment|reimbursement)|"
    r"plan\s+payment\s+of|net\s+payout|final\s+payout|paying\s+you|reimbursing\s+you|we\s+are\s+paying|"
    r"check\s+for|settlement\s+of|remaining\s+balance|your\s+responsibility\s+of|"
    r"total\s+claim|claimed\s+amount|actual\s+cost|eligible\s+charges|deposit\s+of|"
    r"claim\s+for|approved\s+\$)\b",
    re.IGNORECASE,
)
_POLICY_LIMIT_CUE_RE = re.compile(
    r"\b(deductible|sub-?limit|cap|capped\s+at|maximum|max\s+of|limit\s+of|limited\s+to|"
    r"up\s+to|per\s+day|/\s*day|daily\s+limit|daily\s+rate|annual\s+limit|per\s+claim|"
    r"per\s+trip|per\s+occurrence|allowance|benefit\s+limit|coverage\s+limit|policy\s+limit)\b",
    re.IGNORECASE,
)
_APPEAL_CUE_RE = re.compile(
    r"\b(appeals?|grievances?|reconsiderations?|disputes?|internal\s+review|review\s+request)\b",
    re.IGNORECASE,
)

# Letter coverage polarity cues
_LETTER_UNCONDITIONAL_EXCL_RE = re.compile(
    r"\b(permanently\s+excluded|categorically\s+excluded|expressly\s+excluded|"
    r"strictly\s+excluded|is\s+excluded|are\s+excluded|excluded\s+from\s+coverage|"
    r"not\s+covered\s+under\s+(?:your\s+|this\s+)?policy|never\s+covered|"
    r"provides\s+no\s+coverage\s+for|does\s+not\s+cover|offers\s+no\s+coverage|"
    r"completely\s+excluded|excluded\s+under)\b",
    re.IGNORECASE,
)
_LETTER_CONDITIONAL_DENIAL_RE = re.compile(
    r"\b(waiting\s+period|has\s+not\s+elapsed|not\s+yet\s+met|not\s+been\s+met|"
    r"below\s+the\s+deductible|exceeds\s+the|above\s+the|until|unless|after\s+a|"
    r"minimum\s+delay|not\s+a\s+covered\s+reason|did\s+not\s+meet|prior\s+authorization|"
    r"pre-authorization|preauthorization|out-of-network|non-network|lapsed|expired|"
    r"outside\s+the|less\s+than\s+the\s+minimum|only\s+delayed)\b",
    re.IGNORECASE,
)
_LETTER_COVERED_RE = re.compile(
    r"\b(is\s+covered|are\s+covered|fully\s+covered|covered\s+in\s+full|"
    r"eligible\s+for\s+(?:full\s+)?(?:coverage|reimbursement|payment)|"
    r"approved\s+for\s+coverage|we\s+are\s+covering|covers\s+this|"
    r"no\s+exclusion\s+applies|deductible\s+is\s+waived|covered\s+without)\b",
    re.IGNORECASE,
)


class CitationAuditor:
    """Cross-checks drafted EOB/denial letters against an indexed insurance policy."""

    def audit(self, letter: str, policy: IndexedPolicy) -> CitationAuditReport:
        report = CitationAuditReport()
        sentences = split_sents(letter)

        # 1. Clause citation audit
        self._audit_clause_citations(letter, policy, report)

        # 2. Waiting period audit
        self._audit_waiting_periods(letter, sentences, policy, report)

        # 3. Monetary sub-limit / deductible & percentage co-pay audit
        self._audit_monetary_limits(letter, sentences, policy, report)
        self._audit_percentages(letter, sentences, policy, report)

        # 4. Appeal / grievance deadline audit
        self._audit_appeal_deadlines(letter, sentences, policy, report)

        # 5. Exclusion vs. coverage polarity conflict audit
        self._audit_exclusion_conflicts(letter, sentences, policy, report)

        return report

    def _find_span(self, full_text: str, excerpt: str) -> Tuple[int, int]:
        idx = full_text.find(excerpt)
        if idx >= 0:
            return idx, idx + len(excerpt)
        return -1, -1

    def _audit_clause_citations(
        self, letter: str, policy: IndexedPolicy, report: CitationAuditReport
    ) -> None:
        seen_canon: Set[str] = set()
        for m in CLAUSE_ID_PATTERN.finditer(letter):
            raw_cite = m.group(0).strip()
            canon = canonicalize_clause_id(raw_cite)
            disp = display_clause_id(raw_cite)
            if canon in seen_canon:
                continue
            seen_canon.add(canon)

            matched = policy.lookup_clause(raw_cite)
            if matched is not None:
                report.clause_checks.append(
                    ClauseVerificationEntry(
                        cited_id=disp,
                        canonical_id=canon,
                        status="VERIFIED",
                        matched_clause_title=matched.title or matched.clause_id,
                        notes=f"Matched policy clause {matched.clause_id}",
                    )
                )
            else:
                report.clause_checks.append(
                    ClauseVerificationEntry(
                        cited_id=disp,
                        canonical_id=canon,
                        status="PHANTOM",
                        matched_clause_title="",
                        notes="Cited clause identifier does not exist in the indexed policy.",
                    )
                )
                available = ", ".join(c.clause_id for c in policy.clauses[:8]) or "none indexed"
                report.findings.append(
                    AuditFinding(
                        finding_type=AuditFindingType.PHANTOM_CLAUSE_CITATION,
                        severity=FindingSeverity.CRITICAL,
                        letter_excerpt=raw_cite,
                        policy_clause_id=disp,
                        policy_excerpt=f"Indexed clauses: {available}",
                        expected_value="Valid indexed policy clause",
                        found_value=disp,
                        explanation=(
                            f"Letter cites '{disp}', which does not exist in policy "
                            f"{policy.policy_id}."
                        ),
                        span_start=m.start(),
                        span_end=m.end(),
                    )
                )

    def _audit_waiting_periods(
        self,
        letter: str,
        sentences: List[str],
        policy: IndexedPolicy,
        report: CitationAuditReport,
    ) -> None:
        if not policy.all_waiting_periods:
            return

        for sent in sentences:
            if _APPEAL_CUE_RE.search(sent) and not _WAIT_RULE_RE.search(sent):
                continue
            if not _WAIT_RULE_RE.search(sent):
                continue

            cited_clauses = self._clauses_cited_in_sentence(sent, policy)
            sent_topics = [t for t in detect_topics(sent) if t not in ("appeal", "deductible", "copay")]

            for m in _DURATION_PATTERN.finditer(sent):
                # Inspect narrow window around this duration to skip claimant tenure phrases
                pre_window = sent[max(0, m.start() - 45):m.end() + 15]
                if _TENURE_EXCLUSION_RE.search(pre_window):
                    continue
                val = float(m.group("val"))
                unit = m.group("unit").lower()
                found_days = normalize_duration_to_days(val, unit)

                # Candidate policy waiting periods: prefer cited clause, then matching topic
                candidates = [w for c in cited_clauses for w in c.waiting_periods]
                if not candidates:
                    candidates = [
                        w for w in policy.all_waiting_periods
                        if w.topic in sent_topics and w.topic != "general"
                    ]
                if not candidates:
                    # Match same unit family (hours for delays vs months/years for waiting periods)
                    is_hours = unit.startswith(("hour", "hr"))
                    candidates = [
                        w for w in policy.all_waiting_periods
                        if w.unit.startswith(("hour", "hr")) == is_hours
                    ]
                if not candidates:
                    candidates = policy.all_waiting_periods

                if any(durations_match(found_days, w.normalized_days) for w in candidates):
                    continue

                best = candidates[0]
                s0, s1 = self._find_span(letter, m.group(0))
                report.findings.append(
                    AuditFinding(
                        finding_type=AuditFindingType.WAITING_PERIOD_MISMATCH,
                        severity=FindingSeverity.CRITICAL,
                        letter_excerpt=sent,
                        policy_clause_id=best.clause_id or "Policy Schedule",
                        policy_excerpt=f"Policy specifies {best.raw_text} ({best.topic})",
                        expected_value=best.raw_text,
                        found_value=m.group(0),
                        explanation=(
                            f"Waiting/delay period mismatch: letter states '{m.group(0)}' "
                            f"whereas {best.clause_id or 'the policy'} specifies '{best.raw_text}'."
                        ),
                        span_start=s0,
                        span_end=s1,
                    )
                )

    def _audit_monetary_limits(
        self,
        letter: str,
        sentences: List[str],
        policy: IndexedPolicy,
        report: CitationAuditReport,
    ) -> None:
        if not policy.all_monetary_limits:
            return

        known_policy_amounts = {round(m.amount, 2) for m in policy.all_monetary_limits}
        known_adjuster_amounts = {round(a, 2) for a in policy.adjuster_amounts}

        for sent in sentences:
            cited_clauses = self._clauses_cited_in_sentence(sent, policy)
            for m in _MONEY_PATTERN.finditer(sent):
                amt_str = m.group("val").replace(",", "")
                if m.group("cents"):
                    amt_str = f"{amt_str}.{m.group('cents')}"
                found_amt = round(float(amt_str), 2)

                # Tight window immediately adjacent to the dollar figure for claim-specific payout/bill labels
                tight_pre = sent[max(0, m.start() - 32):m.end() + 24]
                if _CLAIM_AMOUNT_CUE_RE.search(tight_pre):
                    continue

                # Local context window around the dollar figure for policy limit/deductible labels
                near = sent[max(0, m.start() - 36):min(len(sent), m.end() + 42)]
                has_policy_cue = bool(_POLICY_LIMIT_CUE_RE.search(near))

                if found_amt in known_adjuster_amounts and not has_policy_cue:
                    continue
                if not has_policy_cue:
                    continue

                # Determine specific topic for this monetary amount
                near_low = near.lower()
                if "deductible" in near_low:
                    topic = "deductible"
                elif "icu" in near_low or "intensive care" in near_low:
                    topic = "icu"
                elif "room" in near_low:
                    topic = "room_rent"
                elif "rental" in near_low:
                    topic = "rental_car"
                else:
                    topics = [t for t in detect_topics(sent) if t != "appeal"]
                    topic = topics[0] if topics else "general"

                # Find matching policy monetary limits
                candidates = [
                    lim for c in cited_clauses for lim in c.monetary_limits
                    if lim.topic == topic or topic == "general"
                ]
                if not candidates and topic != "general":
                    candidates = [lim for lim in policy.all_monetary_limits if lim.topic == topic]
                if not candidates and cited_clauses:
                    candidates = [lim for c in cited_clauses for lim in c.monetary_limits]
                if not candidates:
                    # Only compare globally if the amount isn't any known policy amount
                    if found_amt in known_policy_amounts:
                        continue
                    candidates = policy.all_monetary_limits

                if any(abs(found_amt - lim.amount) < 0.01 for lim in candidates):
                    continue

                # Also allow exact unit-conversion consistency (e.g., $50/day * 30 days = $1,500)
                if found_amt in known_policy_amounts:
                    # Check if the topic matched a DIFFERENT policy limit cleanly
                    same_topic_match = any(
                        abs(found_amt - lim.amount) < 0.01 and lim.topic == topic
                        for lim in policy.all_monetary_limits
                    )
                    if same_topic_match:
                        continue

                best = candidates[0]
                s0, s1 = self._find_span(letter, m.group(0).strip())
                report.findings.append(
                    AuditFinding(
                        finding_type=AuditFindingType.SUBLIMIT_OR_DEDUCTIBLE_MISMATCH,
                        severity=FindingSeverity.CRITICAL,
                        letter_excerpt=sent,
                        policy_clause_id=best.clause_id or "Policy Schedule",
                        policy_excerpt=f"Policy specifies {best.raw_text} ({best.topic})",
                        expected_value=best.raw_text,
                        found_value=m.group(0).strip(),
                        explanation=(
                            f"Sub-limit or deductible mismatch for '{topic}': letter states "
                            f"'{m.group(0).strip()}' whereas {best.clause_id or 'the policy'} "
                            f"specifies '{best.raw_text}'."
                        ),
                        span_start=s0,
                        span_end=s1,
                    )
                )

    def _audit_percentages(
        self,
        letter: str,
        sentences: List[str],
        policy: IndexedPolicy,
        report: CitationAuditReport,
    ) -> None:
        if not policy.all_percentages:
            return

        for sent in sentences:
            cited_clauses = self._clauses_cited_in_sentence(sent, policy)
            for m in _PERCENT_PATTERN.finditer(sent):
                found_pct = float(m.group("val"))
                near = sent[max(0, m.start() - 50):min(len(sent), m.end() + 50)].lower()
                is_copay = any(
                    k in near
                    for k in ("co-pay", "copay", "coinsurance", "co-insurance", "cost-share", "member share", "your share", "reimburse", "covers", "payable")
                )
                if not is_copay:
                    continue

                candidates = [p for c in cited_clauses for p in c.percentages]
                if not candidates:
                    candidates = policy.all_percentages

                # Allow exact match OR complement match (e.g., policy says "80% covered" and letter says "20% coinsurance")
                if any(
                    abs(found_pct - p.percent) < 0.01
                    or (
                        "coinsurance" in near or "co-pay" in near or "copay" in near or "your share" in near
                    ) and abs((100.0 - found_pct) - p.percent) < 0.01
                    and any(
                        k in (policy.lookup_clause(p.clause_id).text.lower() if policy.lookup_clause(p.clause_id) else "")
                        for k in ("covers", "reimburses", "pays")
                    )
                    for p in candidates
                ):
                    continue

                best = candidates[0]
                s0, s1 = self._find_span(letter, m.group(0).strip())
                report.findings.append(
                    AuditFinding(
                        finding_type=AuditFindingType.SUBLIMIT_OR_DEDUCTIBLE_MISMATCH,
                        severity=FindingSeverity.CRITICAL,
                        letter_excerpt=sent,
                        policy_clause_id=best.clause_id or "Policy Schedule",
                        policy_excerpt=f"Policy specifies {best.raw_text}",
                        expected_value=best.raw_text,
                        found_value=m.group(0).strip(),
                        explanation=(
                            f"Co-pay/coinsurance percentage mismatch: letter states "
                            f"'{m.group(0).strip()}' whereas {best.clause_id or 'the policy'} "
                            f"specifies '{best.raw_text}'."
                        ),
                        span_start=s0,
                        span_end=s1,
                    )
                )

    def _audit_appeal_deadlines(
        self,
        letter: str,
        sentences: List[str],
        policy: IndexedPolicy,
        report: CitationAuditReport,
    ) -> None:
        if not policy.all_appeal_deadlines:
            return

        expected_days = {a.days for a in policy.all_appeal_deadlines}
        primary = policy.all_appeal_deadlines[0]

        for sent in sentences:
            if not _APPEAL_CUE_RE.search(sent):
                continue
            for m in _DURATION_PATTERN.finditer(sent):
                val = float(m.group("val"))
                unit = m.group("unit").lower()
                found_days = int(round(normalize_duration_to_days(val, unit)))
                if found_days <= 0:
                    continue
                if any(durations_match(float(found_days), float(exp)) for exp in expected_days):
                    continue
                s0, s1 = self._find_span(letter, m.group(0).strip())
                report.findings.append(
                    AuditFinding(
                        finding_type=AuditFindingType.APPEAL_DEADLINE_MISMATCH,
                        severity=FindingSeverity.WARNING,
                        letter_excerpt=sent,
                        policy_clause_id=primary.clause_id or "Appeals Provision",
                        policy_excerpt=f"Policy allows {primary.raw_text} to file an appeal",
                        expected_value=primary.raw_text,
                        found_value=m.group(0).strip(),
                        explanation=(
                            f"Appeal deadline mismatch: letter states '{m.group(0).strip()}' "
                            f"whereas {primary.clause_id or 'the policy'} allows '{primary.raw_text}'."
                        ),
                        span_start=s0,
                        span_end=s1,
                    )
                )

    def _audit_exclusion_conflicts(
        self,
        letter: str,
        sentences: List[str],
        policy: IndexedPolicy,
        report: CitationAuditReport,
    ) -> None:
        for sent in sentences:
            cited_clauses = self._clauses_cited_in_sentence(sent, policy)
            sent_topics = [
                t for t in detect_topics(sent)
                if t not in ("general", "appeal", "deductible", "copay")
            ]

            claims_uncond_excluded = bool(_LETTER_UNCONDITIONAL_EXCL_RE.search(sent)) and not bool(
                _LETTER_CONDITIONAL_DENIAL_RE.search(sent)
            )
            claims_covered = bool(_LETTER_COVERED_RE.search(sent)) and not claims_uncond_excluded

            if not claims_uncond_excluded and not claims_covered:
                continue

            # Candidate clauses: cited clauses first, then single-topic clauses matching the sentence
            candidates: List[PolicyClause] = list(cited_clauses)
            if not candidates and sent_topics:
                for clause in policy.clauses:
                    overlap = set(sent_topics) & set(clause.topics)
                    if overlap:
                        candidates.append(clause)

            for clause in candidates:
                # Conflict 1: Letter says excluded unconditionally, but clause covers it (possibly up to a sub-limit/after wait)
                if claims_uncond_excluded and clause.coverage_polarity in ("covered", "conditional"):
                    # Make sure the clause doesn't also list an explicit exclusion for a sub-topic mentioned in sent
                    if clause.clause_type == "exclusion":
                        continue
                    # Ensure topic alignment when clause wasn't directly cited
                    if not cited_clauses and not (set(sent_topics) & set(clause.topics)):
                        continue
                    self._mark_clause_conflict(report, clause.canonical_id)
                    s0, s1 = self._find_span(letter, sent)
                    report.findings.append(
                        AuditFinding(
                            finding_type=AuditFindingType.EXCLUSION_COVERAGE_CONFLICT,
                            severity=FindingSeverity.CRITICAL,
                            letter_excerpt=sent,
                            policy_clause_id=clause.clause_id,
                            policy_excerpt=clause.text[:220],
                            expected_value=f"{clause.coverage_polarity.capitalize()} under {clause.clause_id}",
                            found_value="Claimed excluded / not covered",
                            explanation=(
                                f"Exclusion/coverage conflict: letter claims benefit is excluded, "
                                f"but {clause.clause_id} provides {clause.coverage_polarity} coverage."
                            ),
                            span_start=s0,
                            span_end=s1,
                        )
                    )
                    break

                # Conflict 2: Letter says covered/eligible, but clause explicitly excludes it
                if claims_covered and clause.coverage_polarity == "excluded":
                    # Avoid false conflict if another endorsement explicitly overrides/covers the same topic
                    has_override_endorsement = any(
                        c.clause_type in ("endorsement", "rider")
                        and c.coverage_polarity in ("covered", "conditional")
                        and bool(set(sent_topics) & set(c.topics))
                        for c in policy.clauses
                    )
                    if has_override_endorsement and not cited_clauses:
                        continue
                    self._mark_clause_conflict(report, clause.canonical_id)
                    s0, s1 = self._find_span(letter, sent)
                    report.findings.append(
                        AuditFinding(
                            finding_type=AuditFindingType.EXCLUSION_COVERAGE_CONFLICT,
                            severity=FindingSeverity.CRITICAL,
                            letter_excerpt=sent,
                            policy_clause_id=clause.clause_id,
                            policy_excerpt=clause.text[:220],
                            expected_value=f"Excluded under {clause.clause_id}",
                            found_value="Claimed covered / eligible",
                            explanation=(
                                f"Exclusion/coverage conflict: letter asserts coverage, "
                                f"but {clause.clause_id} explicitly excludes this benefit or peril."
                            ),
                            span_start=s0,
                            span_end=s1,
                        )
                    )
                    break

    @staticmethod
    def _clauses_cited_in_sentence(sentence: str, policy: IndexedPolicy) -> List[PolicyClause]:
        found: List[PolicyClause] = []
        seen: Set[str] = set()
        for m in CLAUSE_ID_PATTERN.finditer(sentence):
            clause = policy.lookup_clause(m.group(0))
            if clause is not None and clause.canonical_id not in seen:
                seen.add(clause.canonical_id)
                found.append(clause)
        return found

    @staticmethod
    def _mark_clause_conflict(report: CitationAuditReport, canonical_id: str) -> None:
        for entry in report.clause_checks:
            if entry.canonical_id == canonical_id and entry.status == "VERIFIED":
                entry.status = "CONFLICT"
                entry.notes = "Clause exists, but letter's coverage statement conflicts with clause text."
