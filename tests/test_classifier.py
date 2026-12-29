"""Tests for SHA-256 verified classifier loading and PurePythonXGBoostModel 300-tree evaluation."""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from claim_explanation_verifier.core.classifier import (
    HallucinationClassifier,
    PurePythonXGBoostModel,
    sha256_of,
)
from claim_explanation_verifier.core.config import DEFAULT_MODEL_DIR, FEATURE_ORDER


class TestClassifierAndPurePythonXGBoost(unittest.TestCase):
    def test_sha256_verification_succeeds_on_real_model(self) -> None:
        clf = HallucinationClassifier(
            model_dir=DEFAULT_MODEL_DIR,
            verify_checksum=True,
            force_pure_python=True,
        )
        self.assertEqual(clf.actual_sha256, clf.expected_sha256)
        self.assertEqual(len(clf.features), 17)
        self.assertEqual(clf.features, FEATURE_ORDER)
        self.assertEqual(clf.runtime_engine, "pure_python_xgboost")

    def test_sha256_verification_rejects_tampered_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            shutil.copy(DEFAULT_MODEL_DIR / "hallucination_classifier.json", tmp_dir / "hallucination_classifier.json")
            card = json.loads((DEFAULT_MODEL_DIR / "model_card.json").read_text(encoding="utf-8"))
            card["model_sha256"] = "0" * 64
            (tmp_dir / "model_card.json").write_text(json.dumps(card), encoding="utf-8")

            with self.assertRaises(ValueError):
                HallucinationClassifier(model_dir=tmp_dir, verify_checksum=True)

    def test_pure_python_evaluates_all_300_trees_and_attributions(self) -> None:
        model = PurePythonXGBoostModel(DEFAULT_MODEL_DIR / "hallucination_classifier.json")
        self.assertEqual(model.n_trees, 300)
        self.assertEqual(model.n_features, 17)
        self.assertAlmostEqual(model.base_score, 0.5, places=6)

        faithful_vec = {
            "nli_entail_min": 0.98,
            "nli_entail_mean": 0.99,
            "nli_neutral_max": 0.01,
            "nli_contra_max": 0.002,
            "frac_not_entailed": 0.0,
            "judge_claim_max": 0.004,
            "judge_claim_mean": 0.003,
            "judge_whole_answer": 0.004,
            "summac_min_support": 0.96,
            "summac_mean_support": 0.98,
            "summac_max_contra": 0.002,
            "hyb_unsupported_factual": 0.01,
            "hyb_entity_unsupported": 0.01,
            "hyb_max_neutral_factual": 0.01,
            "lettuce_max_prob": 0.01,
            "lettuce_frac_flagged": 0.0,
            "has_history": 0.0,
        }
        halluc_vec = {
            "nli_entail_min": 0.02,
            "nli_entail_mean": 0.25,
            "nli_neutral_max": 0.20,
            "nli_contra_max": 0.96,
            "frac_not_entailed": 0.75,
            "judge_claim_max": 0.998,
            "judge_claim_mean": 0.85,
            "judge_whole_answer": 0.995,
            "summac_min_support": -0.92,
            "summac_mean_support": -0.40,
            "summac_max_contra": 0.96,
            "hyb_unsupported_factual": 0.80,
            "hyb_entity_unsupported": 0.85,
            "hyb_max_neutral_factual": 0.20,
            "lettuce_max_prob": 0.96,
            "lettuce_frac_flagged": 0.50,
            "has_history": 0.0,
        }

        X = np.array(
            [
                [faithful_vec[f] for f in FEATURE_ORDER],
                [halluc_vec[f] for f in FEATURE_ORDER],
            ],
            dtype=float,
        )
        probs = model.predict_proba(X)[:, 1]
        self.assertLess(probs[0], 0.25)
        self.assertGreater(probs[1], 0.70)

        # Verify path-delta additivity: sum(feature_contribs) + bias == exact margin
        margins = model.predict_margin(X)
        contribs = model.predict_contribs(X)
        self.assertEqual(contribs.shape, (2, 18))
        for i in range(2):
            self.assertAlmostEqual(float(contribs[i].sum()), float(margins[i]), places=5)
            expected_p = 1.0 / (1.0 + math.exp(-float(margins[i])))
            self.assertAlmostEqual(float(probs[i]), expected_p, places=6)

    def test_nan_routing_via_default_left_works_cleanly(self) -> None:
        clf = HallucinationClassifier(
            model_dir=DEFAULT_MODEL_DIR,
            verify_checksum=True,
            force_pure_python=True,
        )
        partial = {
            "summac_min_support": 0.95,
            "summac_mean_support": 0.96,
            "summac_max_contra": 0.01,
            "lettuce_max_prob": 0.02,
            "lettuce_frac_flagged": 0.0,
            "has_history": 0.0,
        }
        p = clf.predict_proba(partial)
        self.assertTrue(0.0 <= p <= 1.0)
        explanations = clf.explain(partial)
        self.assertEqual(len(explanations), 17)

    def test_sha256_helper_matches_card(self) -> None:
        card = json.loads((DEFAULT_MODEL_DIR / "model_card.json").read_text(encoding="utf-8"))
        self.assertEqual(
            sha256_of(DEFAULT_MODEL_DIR / "hallucination_classifier.json"),
            card["model_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
