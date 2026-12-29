"""Pydantic v2 request and response schemas for the Claims Faithfulness Verifier API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class VerifyClaimRequest(BaseModel):
    letter_text: str = Field(..., min_length=5, description="Drafted EOB or claim denial letter.")
    policy_schedule: str = Field(..., min_length=5, description="Indexed policy schedule text.")
    exclusions: str = Field(default="", description="Policy exclusions text.")
    adjuster_notes: str = Field(default="", description="Adjuster coverage determination notes.")
    claim_id: str = Field(default="CLM-UNSPECIFIED", description="Unique claim identifier.")
    policy_id: str = Field(default="POL-UNSPECIFIED", description="Policy identifier.")
    line_of_business: str = Field(
        default="health",
        description="Insurance line of business (health, auto, travel, property, life).",
    )
    claimant_question: str = Field(default="", description="Optional policyholder inquiry.")
    correspondence_history: str = Field(
        default="", description="Optional prior multi-turn correspondence."
    )
    task: str = Field(default="open", description="Detection task framing (open|qa|dialogue|summary).")


class BatchVerifyRequest(BaseModel):
    items: List[VerifyClaimRequest] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Batch of up to 100 drafted EOB/denial letters to verify.",
    )


class ClauseCheckOut(BaseModel):
    cited_id: str
    canonical_id: str
    status: str
    matched_clause_title: str = ""
    notes: str = ""


class AuditFindingOut(BaseModel):
    finding_type: str
    severity: str
    letter_excerpt: str
    policy_clause_id: str
    policy_excerpt: str
    expected_value: str
    found_value: str
    explanation: str


class TriageDecisionOut(BaseModel):
    bucket: str
    calibrated_probability: float
    override_triggered: bool
    override_reasons: List[str]
    reasons: List[str]
    disputed_spans: List[Dict[str, Any]]
    recommended_action: str


class SignalContributionOut(BaseModel):
    feature: str
    contribution: float
    value: Optional[float] = None


class VerifyClaimResponse(BaseModel):
    verification_id: str
    claim_id: str
    policy_id: str
    line_of_business: str
    triage: TriageDecisionOut
    calibrated_probability: float
    clause_verifications: List[ClauseCheckOut]
    audit_findings: List[AuditFindingOut]
    atomic_claims: List[Dict[str, Any]]
    top_signal_contributions: List[SignalContributionOut]
    backend_mode: str
    classifier_engine: str
    latency_seconds: float
    warnings: List[str]
    report_url: str


class BatchVerifyResponse(BaseModel):
    total: int
    triage_distribution: Dict[str, int]
    triage_rates: Dict[str, float]
    override_count: int
    mean_probability: float
    results: List[VerifyClaimResponse]


class FailureCountOut(BaseModel):
    finding_type: str
    count: int


class TriageSummaryResponse(BaseModel):
    total_verifications: int
    counts: Dict[str, int]
    rates: Dict[str, float]
    override_count: int
    mean_probability: float
    mean_latency_seconds: float
    by_line_of_business: Dict[str, int]
    top_failure_types: List[FailureCountOut]


class HealthResponse(BaseModel):
    status: str
    version: str
    backend_mode: str
    classifier_engine: str
    model_sha256_verified: bool
    model_sha256: str
