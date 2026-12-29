"""Core detection engine exports."""

from claim_explanation_verifier.core.classifier import (
    HallucinationClassifier,
    PurePythonXGBoostModel,
    sha256_of,
)
from claim_explanation_verifier.core.config import (
    DEFAULT_MODEL_CARD_PATH,
    DEFAULT_MODEL_DIR,
    DEFAULT_MODEL_PATH,
    FEATURE_ORDER,
    GROUPS,
    INPUT_SIGNALS,
    SIGNAL_GROUPS,
    SIGNAL_LABELS,
    SIGNAL_MODELS,
    SIGNALS,
    DetectorConfig,
    OperatingThresholds,
    TriageThresholds,
)
from claim_explanation_verifier.core.text_utils import (
    clean_text,
    content_tokens,
    input_signals,
    make_example,
    split_sents,
)

__all__ = [
    "DEFAULT_MODEL_CARD_PATH",
    "DEFAULT_MODEL_DIR",
    "DEFAULT_MODEL_PATH",
    "DetectorConfig",
    "FEATURE_ORDER",
    "GROUPS",
    "HallucinationClassifier",
    "INPUT_SIGNALS",
    "OperatingThresholds",
    "PurePythonXGBoostModel",
    "SIGNAL_GROUPS",
    "SIGNAL_LABELS",
    "SIGNAL_MODELS",
    "SIGNALS",
    "TriageThresholds",
    "clean_text",
    "content_tokens",
    "input_signals",
    "make_example",
    "sha256_of",
    "split_sents",
]
