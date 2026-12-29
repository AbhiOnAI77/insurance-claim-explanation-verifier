"""Configuration, pinned model revisions, feature schema, and triage thresholds."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

# Resolve project root cleanly whether installed editable or run from source tree
_THIS_FILE = Path(__file__).resolve()
_CANDIDATE_ROOT = _THIS_FILE.parents[3]
PROJECT_ROOT: Path = (
    _CANDIDATE_ROOT
    if (_CANDIDATE_ROOT / "models" / "model_card.json").exists()
    else Path.cwd()
)

DEFAULT_MODEL_DIR: Path = PROJECT_ROOT / "models"
DEFAULT_MODEL_CARD_PATH: Path = DEFAULT_MODEL_DIR / "model_card.json"
DEFAULT_MODEL_PATH: Path = DEFAULT_MODEL_DIR / "hallucination_classifier.json"

# Pinned Hugging Face model identifiers & commit revisions matching model_card.json
SIGNAL_MODELS: Dict[str, Tuple[str, str]] = {
    "llm": (
        "Qwen/Qwen2.5-7B-Instruct",
        "a09a35458c702b33eeacc393d103063234e8bc28",
    ),
    "nli": (
        "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7",
    ),
    "reranker": (
        "cross-encoder/ms-marco-MiniLM-L-6-v2",
        "233902d25c440f23af6f7d6e94d2946bac0bee0a",
    ),
    "token_detector": (
        "KRLabsOrg/lettucedect-large-modernbert-en-v1",
        "22296c700ef0ba4ab3e5c9afffa0185caaf61e52",
    ),
}

# Exact 16 detection signals grouped by execution family
SIGNAL_GROUPS: Dict[str, List[str]] = {
    "claims": [
        "nli_entail_min",
        "nli_entail_mean",
        "nli_neutral_max",
        "nli_contra_max",
        "frac_not_entailed",
        "judge_claim_max",
        "judge_claim_mean",
    ],
    "whole": ["judge_whole_answer"],
    "summac": [
        "summac_min_support",
        "summac_mean_support",
        "summac_max_contra",
    ],
    "hybrid": [
        "hyb_unsupported_factual",
        "hyb_entity_unsupported",
        "hyb_max_neutral_factual",
    ],
    "lettuce": [
        "lettuce_max_prob",
        "lettuce_frac_flagged",
    ],
}

SIGNALS: List[str] = [feat for feats in SIGNAL_GROUPS.values() for feat in feats]
INPUT_SIGNALS: List[str] = ["has_history"]
FEATURE_ORDER: List[str] = SIGNALS + INPUT_SIGNALS  # Exact 17-feature schema

GROUP_MODELS: Dict[str, Tuple[str, ...]] = {
    "claims": ("llm", "nli"),
    "whole": ("llm",),
    "summac": ("nli",),
    "hybrid": ("llm", "nli"),
    "lettuce": ("token_detector",),
}
GROUPS: List[str] = list(SIGNAL_GROUPS.keys())
FAST_MODE_GROUPS: List[str] = ["summac", "lettuce"]
TASKS: Tuple[str, ...] = ("qa", "dialogue", "summary", "open")

SIGNAL_LABELS: Dict[str, str] = {
    "nli_entail_min": "NLI: support of the weakest claim",
    "nli_entail_mean": "NLI: average claim support",
    "nli_neutral_max": "NLI: claim the policy does not mention",
    "nli_contra_max": "NLI: claim the policy contradicts",
    "frac_not_entailed": "NLI: share of unsupported claims",
    "judge_claim_max": "LLM judge: most doubtful claim",
    "judge_claim_mean": "LLM judge: average claim doubt",
    "judge_whole_answer": "LLM judge: whole EOB letter",
    "summac_min_support": "SummaC: weakest sentence support",
    "summac_mean_support": "SummaC: average sentence support",
    "summac_max_contra": "SummaC: strongest sentence contradiction",
    "hyb_unsupported_factual": "Hybrid: unsupported factual content",
    "hyb_entity_unsupported": "Hybrid: unsupported specific policy facts",
    "hyb_max_neutral_factual": "Hybrid: unmentioned factual sentence",
    "lettuce_max_prob": "LettuceDetect: most suspicious token span",
    "lettuce_frac_flagged": "LettuceDetect: share of flagged tokens",
    "has_history": "Input: multi-turn claim correspondence context",
}

COMPARABLE_BENCHMARKS: Dict[str, List[str]] = {
    "qa": ["halueval_qa", "truthfulqa"],
    "dialogue": ["halueval_dialogue"],
    "summary": ["halueval_summarization"],
    "open": ["expertqa"],
}


@dataclass(frozen=True)
class OperatingThresholds:
    """Calibrated binary decision thresholds from model_card.json."""

    standard: float = 0.50
    high_recall: float = 0.38
    best_accuracy: float = 0.55


@dataclass(frozen=True)
class TriageThresholds:
    """Calibration-driven 3-way adjuster triage thresholds.

    - p < auto_send_max (0.25) + zero critical mismatches -> AUTO_SEND
    - auto_send_max <= p < adjuster_review_max (0.65) -> ADJUSTER_REVIEW
    - p >= adjuster_review_max (0.65) OR critical mismatch -> BLOCK_REWRITE
    """

    auto_send_max: float = 0.25
    adjuster_review_max: float = 0.65
    claim_contradiction_review_min: float = 0.45


@dataclass
class DetectorConfig:
    """Runtime configuration for the claim-explanation verification engine."""

    backend: str = "cpu"  # "cpu" (lightweight deterministic proxy) | "gpu" (4-model HF suite)
    mode: str = "full"  # "full" (all 16 signals) | "fast" (encoder-only on GPU)
    device: str = "cuda:0"
    model_dir: Path = field(default_factory=lambda: DEFAULT_MODEL_DIR)
    verify_checksum: bool = True
    force_pure_python_xgb: bool = False
    operating_thresholds: OperatingThresholds = field(default_factory=OperatingThresholds)
    triage_thresholds: TriageThresholds = field(default_factory=TriageThresholds)
    quantize_llm: bool | None = None
    audit_db_path: Path | None = None
    audit_log_path: Path | None = None

    @property
    def model_card_path(self) -> Path:
        return Path(self.model_dir) / "model_card.json"

    @property
    def model_path(self) -> Path:
        return Path(self.model_dir) / "hallucination_classifier.json"
