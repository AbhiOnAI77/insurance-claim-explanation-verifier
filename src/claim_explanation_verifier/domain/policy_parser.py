"""Structured Policy Schedule & Exclusions parser for insurance claim verification."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from claim_explanation_verifier.core.text_utils import clean_text

# Matches named insurance policy clause identifiers:
# Section 4.2(b), Sec. 4.2(b), Exclusion 3.1, Clause 7(a), Endorsement B-2, Rider R-4, Article 5, Benefit 2.1, Schedule A-1
_CLAUSE_PREFIX_MAP: Dict[str, str] = {
    "section": "section",
    "sec": "section",
    "exclusion": "exclusion",
    "excl": "exclusion",
    "clause": "clause",
    "cl": "clause",
    "endorsement": "endorsement",
    "end": "endorsement",
    "rider": "rider",
    "article": "article",
    "art": "article",
    "benefit": "benefit",
    "schedule": "schedule",
    "part": "part",
}

CLAUSE_ID_PATTERN = re.compile(
    r"\b(?P<kind>Sections?|Sec\.?|Exclusions?|Excl\.?|Clauses?|Cl\.?|"
    r"Endorsements?|End\.?|Riders?|Articles?|Art\.?|Benefits?|Schedules?|Part)"
    r"\s+(?P<num>(?:[A-Z]-?\d+(?:\.\d+)*|\d+(?:\.\d+)*|[IVX]+\.\d+)(?:\s*\([a-z0-9]+\))*)",
    re.IGNORECASE,
)

# Header line detector at the start of a policy clause block
_CLAUSE_HEADER_LINE = re.compile(
    r"^\s*(?:[\-\*\u2022]\s*)?"
    r"(?P<id>(?:Section|Sec\.?|Exclusion|Excl\.?|Clause|Cl\.?|Endorsement|End\.?|"
    r"Rider|Article|Art\.?|Benefit|Schedule|Part)\s+"
    r"(?:[A-Z]-?\d+(?:\.\d+)*|\d+(?:\.\d+)*|[IVX]+\.\d+)(?:\s*\([a-z0-9]+\))*)"
    r"\s*(?:[:\-\u2013\u2014]\s*(?P<rest>.*))?$",
    re.IGNORECASE,
)

_DURATION_PATTERN = re.compile(
    r"\b(?P<val>\d+(?:\.\d+)?)\s*[-\s]?(?P<unit>hours?|hrs?|days?|weeks?|months?|mos?|years?|yrs?)\b",
    re.IGNORECASE,
)

_MONEY_PATTERN = re.compile(
    r"\$\s*(?P<val>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<cents>\d{2}))?"
    r"(?:\s*(?P<unit>per\s+day|/\s*day|daily|per\s+claim|per\s+occurrence|per\s+incident|"
    r"per\s+trip|per\s+person|per\s+year|/\s*year|annually|annual|lifetime|total|maximum|max))?",
    re.IGNORECASE,
)

_PERCENT_PATTERN = re.compile(
    r"\b(?P<val>\d+(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)

_TOPIC_KEYWORDS: List[Tuple[str, Tuple[str, ...]]] = [
    ("pre_existing", ("pre-existing", "preexisting", "prior condition", "existing condition")),
    ("maternity", ("maternity", "pregnancy", "childbirth", "obstetric", "delivery", "c-section", "cesarean")),
    ("icu", ("icu", "intensive care")),
    ("room_rent", ("room rent", "room and board", "hospital room", "semi-private", "private room", "daily room")),
    ("dental", ("dental", "orthodontic", "tooth", "teeth")),
    ("rental_car", ("rental", "substitute vehicle", "rental vehicle", "rental car")),
    ("oem_parts", ("oem", "original equipment", "aftermarket")),
    ("commercial_use", ("commercial", "rideshare", "ride-share", "uber", "lyft", "delivery", "for hire", "livery")),
    ("towing", ("towing", "roadside")),
    ("collision", ("collision", "comprehensive", "windshield", "glass")),
    ("baggage_delay", ("baggage delay", "delayed baggage", "luggage delay", "delayed luggage")),
    ("baggage_loss", ("baggage", "luggage", "personal effects", "lost baggage")),
    ("trip_delay", ("trip delay", "flight delay", "travel delay")),
    ("trip_cancellation", ("trip cancellation", "trip interruption", "cancel", "cancellation")),
    ("adventure_sports", ("adventure sport", "extreme sport", "skydiving", "scuba", "mountaineering", "bungee", "heli-skiing", "racing")),
    ("medical_evacuation", ("evacuation", "repatriation")),
    ("emergency_medical", ("emergency medical", "overseas medical", "medical expense")),
    ("orthopedic", ("orthopedic", "joint replacement", "knee", "hip", "cataract", "hernia", "specific procedure", "specified procedure")),
    ("deductible", ("deductible",)),
    ("copay", ("co-pay", "copay", "coinsurance", "co-insurance", "cost-share", "cost share")),
    ("appeal", ("appeal", "grievance", "reconsideration", "dispute", "internal review")),
    ("initial_wait", ("initial waiting", "general waiting", "enrollment waiting", "inception")),
]


def canonicalize_clause_id(raw_id: str) -> str:
    """Normalize a clause identifier such as 'Sec. 4.2 (b)' -> 'section 4.2(b)'."""
    text = re.sub(r"\s+", " ", str(raw_id or "").strip())
    m = CLAUSE_ID_PATTERN.search(text)
    if not m:
        return text.lower()
    kind_raw = m.group("kind").rstrip(".sS").lower()
    if kind_raw not in _CLAUSE_PREFIX_MAP:
        kind_raw = m.group("kind").rstrip(".").lower()
        if kind_raw.endswith("s") and kind_raw[:-1] in _CLAUSE_PREFIX_MAP:
            kind_raw = kind_raw[:-1]
    kind = _CLAUSE_PREFIX_MAP.get(kind_raw, kind_raw)
    num = re.sub(r"\s+", "", m.group("num")).lower()
    return f"{kind} {num}"


def display_clause_id(raw_id: str) -> str:
    """Return a clean human-readable clause ID such as 'Section 4.2(b)'."""
    canon = canonicalize_clause_id(raw_id)
    parts = canon.split(" ", 1)
    if len(parts) == 2:
        kind, num = parts
        # Keep letter prefix uppercase for Endorsement B-2 / Rider R-4
        num_disp = re.sub(r"^([a-z])(?=[-0-9])", lambda m: m.group(1).upper(), num)
        return f"{kind.capitalize()} {num_disp}"
    return raw_id.strip()


def normalize_duration_to_days(value: float, unit: str) -> float:
    """Convert a duration expression into approximate days for cross-unit comparison."""
    u = unit.lower().rstrip("s")
    if u in ("hour", "hr"):
        return value / 24.0
    if u == "day":
        return value
    if u == "week":
        return value * 7.0
    if u in ("month", "mo"):
        return value * 30.0
    if u in ("year", "yr"):
        return value * 365.0
    return value


def durations_match(days_a: float, days_b: float) -> bool:
    """Compare two normalized durations, treating e.g. 12 months == 1 year and 180 days == 6 months."""
    if days_a <= 0 or days_b <= 0:
        return abs(days_a - days_b) < 1e-6
    ratio = abs(days_a - days_b) / max(days_a, days_b)
    return ratio <= 0.04


def detect_topics(text: str) -> List[str]:
    """Identify insurance domain topics referenced in a snippet."""
    low = text.lower()
    found: List[str] = []
    for topic, keywords in _TOPIC_KEYWORDS:
        if any(kw in low for kw in keywords):
            found.append(topic)
    return found or ["general"]


def infer_coverage_polarity(text: str, clause_kind: str = "") -> str:
    """Classify a policy clause's coverage stance: excluded | covered | conditional | neutral."""
    low = text.lower()
    is_excl_section = clause_kind == "exclusion"

    has_conditional = bool(
        re.search(
            r"\b(after a|subject to|waiting period|provided that|only if|when|up to|capped at|"
            r"minimum delay|delayed at least|must exceed|once the deductible)\b",
            low,
        )
    )
    has_excluded = bool(
        re.search(
            r"\b(is excluded|are excluded|excluded from coverage|not covered|no coverage|"
            r"does not cover|will not cover|will not pay|ineligible|specifically excluded|"
            r"permanently excluded|not eligible)\b",
            low,
        )
    )
    has_covered = bool(
        re.search(
            r"\b(is covered|are covered|covers|will cover|will pay|reimburses|reimbursed|"
            r"eligible for|payable up to|covered up to|benefits include|provides coverage|"
            r"included under|covered after)\b",
            low,
        )
    )

    if is_excl_section and not has_covered:
        return "excluded"
    if has_excluded and not has_covered:
        return "excluded"
    if has_covered and has_conditional:
        return "conditional"
    if has_covered and not has_excluded:
        return "covered"
    if is_excl_section:
        return "excluded"
    return "neutral"


@dataclass(frozen=True)
class WaitingPeriod:
    value: float
    unit: str
    normalized_days: float
    topic: str
    raw_text: str
    clause_id: str = ""


@dataclass(frozen=True)
class MonetaryLimit:
    amount: float
    unit: str
    topic: str
    raw_text: str
    clause_id: str = ""


@dataclass(frozen=True)
class PercentageTerm:
    percent: float
    topic: str
    raw_text: str
    clause_id: str = ""


@dataclass(frozen=True)
class AppealDeadline:
    days: int
    raw_text: str
    clause_id: str = ""


@dataclass
class PolicyClause:
    clause_id: str
    canonical_id: str
    clause_type: str
    title: str
    text: str
    topics: List[str] = field(default_factory=list)
    waiting_periods: List[WaitingPeriod] = field(default_factory=list)
    monetary_limits: List[MonetaryLimit] = field(default_factory=list)
    percentages: List[PercentageTerm] = field(default_factory=list)
    appeal_deadlines: List[AppealDeadline] = field(default_factory=list)
    coverage_polarity: str = "neutral"


@dataclass
class IndexedPolicy:
    policy_id: str
    line_of_business: str
    clauses: List[PolicyClause]
    clause_map: Dict[str, PolicyClause]
    all_waiting_periods: List[WaitingPeriod]
    all_monetary_limits: List[MonetaryLimit]
    all_percentages: List[PercentageTerm]
    all_appeal_deadlines: List[AppealDeadline]
    adjuster_notes: str = ""
    adjuster_amounts: List[float] = field(default_factory=list)
    raw_schedule: str = ""
    raw_exclusions: str = ""

    def lookup_clause(self, raw_id: str) -> Optional[PolicyClause]:
        """Look up a clause by exact canonical ID or valid parent section prefix."""
        canon = canonicalize_clause_id(raw_id)
        if canon in self.clause_map:
            return self.clause_map[canon]
        # Allow parent reference (e.g. "Section 4.2" when policy defines "Section 4.2(b)")
        for existing_id, clause in self.clause_map.items():
            if existing_id.startswith(canon + "(") or existing_id.startswith(canon + "."):
                return clause
        # Allow sub-clause reference if the parent clause explicitly contains that sub-marker inline
        parent_match = re.match(r"^([a-z]+\s+[a-z0-9.\-]+)(\([a-z0-9]+\))$", canon)
        if parent_match:
            parent_id, sub_marker = parent_match.group(1), parent_match.group(2)
            parent_clause = self.clause_map.get(parent_id)
            if parent_clause and sub_marker.lower() in parent_clause.text.lower():
                return parent_clause
        return None


def _extract_waiting_periods(text: str, clause_id: str = "") -> List[WaitingPeriod]:
    results: List[WaitingPeriod] = []
    wait_cue = re.compile(
        r"\b(wait|waiting|elimination|cooling|delay|delayed|minimum\s+delay|"
        r"pre-existing|preexisting|after\s+enrollment|continuous\s+coverage|"
        r"prior\s+to\s+coverage|consecutive\s+hours)\b",
        re.IGNORECASE,
    )
    appeal_cue = re.compile(
        r"\b(appeals?|grievances?|reconsiderations?|disputes?|file\s+a\s+claim|submit\s+proof|notice\s+of\s+loss)\b",
        re.IGNORECASE,
    )
    for m in _DURATION_PATTERN.finditer(text):
        start, end = max(0, m.start() - 75), min(len(text), m.end() + 75)
        window = text[start:end]
        if appeal_cue.search(window) and not wait_cue.search(window):
            continue
        if not wait_cue.search(window):
            continue
        val = float(m.group("val"))
        unit = m.group("unit").lower()
        days = normalize_duration_to_days(val, unit)
        topics = [t for t in detect_topics(window) if t not in ("appeal", "deductible", "copay")]
        topic = topics[0] if topics else "general"
        results.append(
            WaitingPeriod(
                value=val,
                unit=unit,
                normalized_days=days,
                topic=topic,
                raw_text=m.group(0),
                clause_id=clause_id,
            )
        )
    return results


def _normalize_money_unit(raw_unit: Optional[str], window: str) -> str:
    combined = f"{raw_unit or ''} {window}".lower()
    if any(k in combined for k in ("per day", "/day", "/ day", "daily")):
        return "per_day"
    if any(k in combined for k in ("per trip", "per journey")):
        return "per_trip"
    if any(k in combined for k in ("per year", "/year", "/ year", "annual", "annually")):
        return "annual"
    if any(k in combined for k in ("per claim", "per occurrence", "per incident", "per accident")):
        return "per_claim"
    if "lifetime" in combined:
        return "lifetime"
    return "flat"


def _extract_monetary_limits(text: str, clause_id: str = "") -> List[MonetaryLimit]:
    results: List[MonetaryLimit] = []
    for m in _MONEY_PATTERN.finditer(text):
        amt_str = m.group("val").replace(",", "")
        if m.group("cents"):
            amt_str = f"{amt_str}.{m.group('cents')}"
        amount = float(amt_str)
        start, end = max(0, m.start() - 80), min(len(text), m.end() + 80)
        window = text[start:end]
        unit = _normalize_money_unit(m.group("unit"), window)
        topics = [t for t in detect_topics(window) if t != "appeal"]
        # Prefer the subject immediately preceding the dollar amount before falling back to post-context
        pre = text[max(0, m.start() - 42):m.start()].lower()
        near = text[max(0, m.start() - 35):min(len(text), m.end() + 35)].lower()
        if "deductible" in pre or "deductible" in text[m.end():min(len(text), m.end() + 22)].lower():
            topic = "deductible"
        elif "icu" in pre or "intensive care" in pre:
            topic = "icu"
        elif "room" in pre:
            topic = "room_rent"
        elif "rental" in pre:
            topic = "rental_car"
        elif "deductible" in near:
            topic = "deductible"
        elif "icu" in near or "intensive care" in near:
            topic = "icu"
        elif "room" in near:
            topic = "room_rent"
        elif "rental" in near:
            topic = "rental_car"
        else:
            topics = [t for t in detect_topics(pre or window) if t != "appeal"]
            topic = topics[0] if topics else "general"
        results.append(
            MonetaryLimit(
                amount=amount,
                unit=unit,
                topic=topic,
                raw_text=m.group(0).strip(),
                clause_id=clause_id,
            )
        )
    return results


def _extract_percentages(text: str, clause_id: str = "") -> List[PercentageTerm]:
    results: List[PercentageTerm] = []
    for m in _PERCENT_PATTERN.finditer(text):
        pct = float(m.group("val"))
        start, end = max(0, m.start() - 65), min(len(text), m.end() + 65)
        window = text[start:end]
        near = window.lower()
        if any(k in near for k in ("co-pay", "copay", "coinsurance", "co-insurance", "cost-share", "member share", "your share")):
            topic = "copay"
        elif "depreciation" in near:
            topic = "depreciation"
        else:
            topics = detect_topics(window)
            topic = topics[0] if topics else "copay"
        results.append(
            PercentageTerm(
                percent=pct,
                topic=topic,
                raw_text=m.group(0).strip(),
                clause_id=clause_id,
            )
        )
    return results


def _extract_appeal_deadlines(text: str, clause_id: str = "") -> List[AppealDeadline]:
    results: List[AppealDeadline] = []
    appeal_cue = re.compile(
        r"\b(appeals?|grievances?|reconsiderations?|disputes?|internal\s+review|review\s+request)\b",
        re.IGNORECASE,
    )
    for m in _DURATION_PATTERN.finditer(text):
        start, end = max(0, m.start() - 90), min(len(text), m.end() + 90)
        window = text[start:end]
        if not appeal_cue.search(window):
            continue
        val = float(m.group("val"))
        unit = m.group("unit").lower()
        days = int(round(normalize_duration_to_days(val, unit)))
        if days > 0:
            results.append(
                AppealDeadline(
                    days=days,
                    raw_text=m.group(0).strip(),
                    clause_id=clause_id,
                )
            )
    return results


class PolicyParser:
    """Parses insurance policy schedules, exclusions, and adjuster notes into indexed clauses."""

    def parse(
        self,
        policy_schedule: str,
        exclusions: str = "",
        adjuster_notes: str = "",
        policy_id: str = "POL-UNKNOWN",
        line_of_business: str = "health",
    ) -> IndexedPolicy:
        clauses: List[PolicyClause] = []
        clause_map: Dict[str, PolicyClause] = {}

        blocks = self._split_into_clause_blocks(policy_schedule, default_prefix="Schedule")
        if exclusions.strip():
            blocks.extend(self._split_into_clause_blocks(exclusions, default_prefix="Exclusion"))

        for raw_id, title, body in blocks:
            canon = canonicalize_clause_id(raw_id)
            disp = display_clause_id(raw_id)
            kind = canon.split(" ", 1)[0] if " " in canon else "section"
            full_text = f"{title}: {body}".strip(": ") if title else body
            clause = PolicyClause(
                clause_id=disp,
                canonical_id=canon,
                clause_type=kind,
                title=title,
                text=clean_text(full_text),
                topics=detect_topics(full_text),
                waiting_periods=_extract_waiting_periods(full_text, disp),
                monetary_limits=_extract_monetary_limits(full_text, disp),
                percentages=_extract_percentages(full_text, disp),
                appeal_deadlines=_extract_appeal_deadlines(full_text, disp),
                coverage_polarity=infer_coverage_polarity(full_text, kind),
            )
            if canon in clause_map:
                # Merge duplicate clause headers cleanly
                existing = clause_map[canon]
                existing.text = clean_text(f"{existing.text} {clause.text}")
                existing.waiting_periods.extend(clause.waiting_periods)
                existing.monetary_limits.extend(clause.monetary_limits)
                existing.percentages.extend(clause.percentages)
                existing.appeal_deadlines.extend(clause.appeal_deadlines)
                existing.topics = sorted(set(existing.topics + clause.topics))
            else:
                clauses.append(clause)
                clause_map[canon] = clause

        all_waits = [w for c in clauses for w in c.waiting_periods]
        all_limits = [m for c in clauses for m in c.monetary_limits]
        all_pcts = [p for c in clauses for p in c.percentages]
        all_appeals = [a for c in clauses for a in c.appeal_deadlines]

        adj_amounts = [m.amount for m in _extract_monetary_limits(adjuster_notes, "Adjuster Notes")]

        return IndexedPolicy(
            policy_id=policy_id,
            line_of_business=line_of_business.lower(),
            clauses=clauses,
            clause_map=clause_map,
            all_waiting_periods=all_waits,
            all_monetary_limits=all_limits,
            all_percentages=all_pcts,
            all_appeal_deadlines=all_appeals,
            adjuster_notes=clean_text(adjuster_notes),
            adjuster_amounts=adj_amounts,
            raw_schedule=policy_schedule,
            raw_exclusions=exclusions,
        )

    def _split_into_clause_blocks(
        self, text: str, default_prefix: str = "Section"
    ) -> List[Tuple[str, str, str]]:
        """Extract `(clause_id, title, body)` tuples from structured or semi-structured policy text."""
        raw_lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
        if not raw_lines:
            return []

        blocks: List[Tuple[str, str, str]] = []
        current_id: Optional[str] = None
        current_title: str = ""
        current_lines: List[str] = []
        fallback_counter = 1

        for line in raw_lines:
            m = _CLAUSE_HEADER_LINE.match(line)
            if m:
                if current_id is not None:
                    blocks.append((current_id, current_title, " ".join(current_lines).strip()))
                current_id = m.group("id").strip()
                rest = (m.group("rest") or "").strip()
                # If rest has "Title — body" or "Title: body", split title cleanly
                title_split = re.match(r"^([^.:]{3,65})(?:\s*[\-\u2013\u2014:]\s+)(.+)$", rest)
                if title_split:
                    current_title = title_split.group(1).strip()
                    current_lines = [title_split.group(2).strip()]
                else:
                    current_title = ""
                    current_lines = [rest] if rest else []
            else:
                # Check if an inline clause ID begins mid-paragraph only when no active header
                if current_id is None:
                    inline_m = CLAUSE_ID_PATTERN.search(line)
                    if inline_m:
                        current_id = inline_m.group(0).strip()
                        current_title = ""
                        current_lines = [line]
                    else:
                        current_id = f"{default_prefix} {fallback_counter}"
                        fallback_counter += 1
                        current_title = ""
                        current_lines = [line]
                else:
                    current_lines.append(line)

        if current_id is not None:
            blocks.append((current_id, current_title, " ".join(current_lines).strip()))

        return blocks

    def build_reference_passages(self, indexed_policy: IndexedPolicy) -> List[str]:
        """Build multi-passage reference context preserving clause headers for accurate NLI grounding."""
        passages: List[str] = []
        for clause in indexed_policy.clauses:
            header = f"[{clause.clause_id}"
            if clause.title:
                header += f" — {clause.title}"
            header += "]"
            passages.append(f"{header} {clause.text}")
        if indexed_policy.adjuster_notes:
            passages.append(f"[Adjuster Determination Notes] {indexed_policy.adjuster_notes}")
        if not passages and indexed_policy.raw_schedule.strip():
            passages.append(clean_text(indexed_policy.raw_schedule))
        return passages
