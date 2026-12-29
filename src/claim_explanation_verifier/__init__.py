"""Insurance Claim-Decision & EOB Faithfulness Verifier."""

from claim_explanation_verifier.core.classifier import (
    HallucinationClassifier,
    PurePythonXGBoostModel,
)
from claim_explanation_verifier.core.config import DetectorConfig, TriageThresholds
from claim_explanation_verifier.core.extractors import (
    BaseSignalExtractor,
    GPUSignalExtractor,
    LightweightCPUExtractor,
)
from claim_explanation_verifier.domain.citation_auditor import (
    AuditFinding,
    AuditFindingType,
    CitationAuditor,
    CitationAuditReport,
)
from claim_explanation_verifier.domain.engine import (
    ClaimVerificationEngine,
    ClaimVerificationRequest,
    ClaimVerificationResult,
)
from claim_explanation_verifier.domain.policy_parser import IndexedPolicy, PolicyParser
from claim_explanation_verifier.domain.telemetry import (
    AppealDefenseReport,
    StructuredAuditLogger,
    TriageMetricsStore,
)
from claim_explanation_verifier.domain.triage_router import (
    AdjusterTriageRouter,
    TriageBucket,
    TriageDecision,
)

__version__ = "1.0.0"

__all__ = [
    "AdjusterTriageRouter",
    "AppealDefenseReport",
    "AuditFinding",
    "AuditFindingType",
    "BaseSignalExtractor",
    "CitationAuditReport",
    "CitationAuditor",
    "ClaimVerificationEngine",
    "ClaimVerificationRequest",
    "ClaimVerificationResult",
    "DetectorConfig",
    "GPUSignalExtractor",
    "HallucinationClassifier",
    "IndexedPolicy",
    "LightweightCPUExtractor",
    "PolicyParser",
    "PurePythonXGBoostModel",
    "StructuredAuditLogger",
    "TriageBucket",
    "TriageDecision",
    "TriageMetricsStore",
    "TriageThresholds",
    "__version__",
]
