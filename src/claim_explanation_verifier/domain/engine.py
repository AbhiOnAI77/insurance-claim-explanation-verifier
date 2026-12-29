"""End-to-end Insurance Claim-Decision & EOB Faithfulness Verification Engine."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from claim_explanation_verifier.core.classifier import HallucinationClassifier
from claim_explanation_verifier.core.config import (
    COMPARABLE_BENCHMARKS,
    FEATURE_ORDER,
    SIGNALS,
    DetectorConfig,
)
from claim_explanation_verifier.core.extractors import (
    BaseSignalExtractor,
    GPUSignalExtractor,
    LightweightCPUExtractor,
)
from claim_explanation_verifier.core.text_utils import input_signals, make_example
from claim_explanation_verifier.domain.citation_auditor import (
    CitationAuditReport,
    CitationAuditor,
)
from claim_explanation_verifier.domain.policy_parser import IndexedPolicy, PolicyParser
from claim_explanation_verifier.domain.telemetry import (
    AppealDefenseReport,
    StructuredAuditLogger,
    TriageMetricsStore,
    utc_now_iso,
)
from claim_explanation_verifier.domain.triage_router import (
    AdjusterTriageRouter,
    TriageDecision,
)


@dataclass
class ClaimVerificationRequest:
    """Input payload for verifying a drafted EOB or claim denial letter."""

    letter_text: str
    policy_schedule: str
    exclusions: str = ""
    adjuster_notes: str = ""
    claim_id: str = "CLM-UNSPECIFIED"
    policy_id: str = "POL-UNSPECIFIED"
    line_of_business: str = "health"  # health | auto | travel | property | life
    claimant_question: str = ""
    correspondence_history: str = ""
    task: str = "open"


@dataclass
class ClaimVerificationResult:
    """Complete output of an EOB / claim-denial faithfulness check."""

    verification_id: str
    claim_id: str
    policy_id: str
    line_of_business: str
    calibrated_probability: float
    triage: TriageDecision
    audit_report: CitationAuditReport
    indexed_policy: IndexedPolicy
    claims: List[Dict[str, Any]]
    flagged_spans: List[Any]
    signals: Dict[str, float]
    contributions: List[Dict[str, Any]]
    report: AppealDefenseReport
    backend_mode: str
    classifier_engine: str
    latency_seconds: float
    warnings: List[str] = field(default_factory=list)
    reliability: Dict[str, float] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "verification_id": self.verification_id,
            "claim_id": self.claim_id,
            "policy_id": self.policy_id,
            "line_of_business": self.line_of_business,
            "triage_bucket": self.triage.bucket.value,
            "calibrated_probability": round(self.calibrated_probability, 4),
            "override_triggered": self.triage.override_triggered,
            "finding_count": len(self.audit_report.findings),
            "finding_types": [f.finding_type.value for f in self.audit_report.findings],
            "verified_clauses": self.audit_report.verified_clause_ids,
            "phantom_clauses": self.audit_report.phantom_clause_ids,
            "backend_mode": self.backend_mode,
            "latency_seconds": round(self.latency_seconds, 4),
        }


class ClaimVerificationEngine:
    """Orchestrates policy parsing, multi-signal extraction, XGBoost scoring, citation auditing,
    3-way adjuster triage, Appeal-Defense report generation, and structured telemetry.
    """

    def __init__(
        self,
        config: Optional[DetectorConfig] = None,
        extractor: Optional[BaseSignalExtractor] = None,
        classifier: Optional[HallucinationClassifier] = None,
        metrics_store: Optional[TriageMetricsStore] = None,
        audit_logger: Optional[StructuredAuditLogger] = None,
    ) -> None:
        self.config = config or DetectorConfig()
        self.policy_parser = PolicyParser()
        self.citation_auditor = CitationAuditor()
        self.triage_router = AdjusterTriageRouter(self.config.triage_thresholds)

        self.classifier = classifier or HallucinationClassifier(
            model_dir=self.config.model_dir,
            verify_checksum=self.config.verify_checksum,
            force_pure_python=self.config.force_pure_python_xgb,
        )

        if extractor is not None:
            self.extractor = extractor
        elif self.config.backend.lower() == "gpu":
            self.extractor = GPUSignalExtractor(
                device=self.config.device,
                quantize=self.config.quantize_llm,
                mode=self.config.mode,
            )
        else:
            self.extractor = LightweightCPUExtractor()

        self.metrics_store = metrics_store or TriageMetricsStore(self.config.audit_db_path)
        self.audit_logger = audit_logger or StructuredAuditLogger(self.config.audit_log_path)

    def verify(self, req: ClaimVerificationRequest) -> ClaimVerificationResult:
        t0 = time.perf_counter()
        verification_id = f"ver_{uuid.uuid4().hex[:12]}"

        # 1. Parse policy schedule, exclusions, and adjuster notes into structured clauses
        indexed_policy = self.policy_parser.parse(
            policy_schedule=req.policy_schedule,
            exclusions=req.exclusions,
            adjuster_notes=req.adjuster_notes,
            policy_id=req.policy_id,
            line_of_business=req.line_of_business,
        )
        passages = self.policy_parser.build_reference_passages(indexed_policy)

        # 2. Run deterministic insurance policy citation, numeric, waiting-period & exclusion audit
        audit_report = self.citation_auditor.audit(req.letter_text, indexed_policy)

        # 3. Build standardized detection input & extract 16 signals (+ has_history)
        question = (
            req.claimant_question
            or f"Explain the coverage decision for {req.line_of_business} insurance claim {req.claim_id}."
        )
        example = make_example(
            response=req.letter_text,
            reference=passages,
            question=question,
            task="dialogue" if req.correspondence_history.strip() else req.task,
            history=req.correspondence_history,
        )

        extracted = self.extractor.score(
            example,
            indexed_policy=indexed_policy,
            audit_report=audit_report,
        )

        signal_values: Dict[str, float] = {
            f: float(extracted["values"].get(f, np.nan)) for f in SIGNALS
        }
        signal_values.update(input_signals(example))

        # 4. Score with SHA-256 verified 300-tree XGBoost classifier + feature attributions
        probability = self.classifier.predict_proba(signal_values)
        raw_contribs = self.classifier.explain(signal_values)
        contributions = [
            {
                "feature": feat,
                "contribution": round(contrib, 4),
                "value": (round(val, 4) if val == val else None),
            }
            for feat, contrib, val in raw_contribs
        ]

        claims = list(extracted.get("details", {}).get("claims", []))
        flagged_spans = list(extracted.get("details", {}).get("flagged_spans", []))

        # 5. Calibration-driven 3-way Adjuster Triage Router (with critical safety overrides)
        triage = self.triage_router.route(
            probability=probability,
            audit_report=audit_report,
            claims=claims,
            flagged_spans=flagged_spans,
            letter_text=req.letter_text,
        )

        warnings: List[str] = [
            f"{grp} signals unavailable ({err})"
            for grp, err in extracted.get("errors", {}).items()
        ]
        if self.extractor.is_proxy:
            warnings.append(
                "Running in CPU lightweight proxy mode (dev/CI/demo). Deploy with --backend gpu "
                "for the pinned 4-model DeBERTa/Qwen/MiniLM/LettuceDetect neural pipeline."
            )

        per_ds = self.classifier.card.get("metrics", {}).get("test_per_dataset", {})
        comparable = COMPARABLE_BENCHMARKS.get(example["task"], ["expertqa"])
        reliability = {d: float(per_ds[d]["roc_auc"]) for d in comparable if d in per_ds}

        latency = time.perf_counter() - t0

        # 6. Build Appeal-Defense Report, emit telemetry, persist to SQLite store
        report = AppealDefenseReport(
            verification_id=verification_id,
            claim_id=req.claim_id,
            policy_id=req.policy_id,
            line_of_business=req.line_of_business.lower(),
            created_at=utc_now_iso(),
            backend_mode=self.extractor.backend_name,
            model_sha256=self.classifier.actual_sha256,
            triage=triage,
            letter_text=req.letter_text,
            audit_report=audit_report,
            claims=claims,
            contributions=contributions,
            signals={f: signal_values[f] for f in FEATURE_ORDER},
            latency_seconds=latency,
            warnings=warnings,
        )

        self.audit_logger.log_verification(report)
        self.metrics_store.record(report)

        return ClaimVerificationResult(
            verification_id=verification_id,
            claim_id=req.claim_id,
            policy_id=req.policy_id,
            line_of_business=req.line_of_business.lower(),
            calibrated_probability=probability,
            triage=triage,
            audit_report=audit_report,
            indexed_policy=indexed_policy,
            claims=claims,
            flagged_spans=flagged_spans,
            signals={f: signal_values[f] for f in FEATURE_ORDER},
            contributions=contributions,
            report=report,
            backend_mode=self.extractor.backend_name,
            classifier_engine=self.classifier.runtime_engine,
            latency_seconds=latency,
            warnings=warnings,
            reliability=reliability,
        )

    def verify_batch(
        self, requests: Sequence[ClaimVerificationRequest]
    ) -> List[ClaimVerificationResult]:
        return [self.verify(req) for req in requests]
