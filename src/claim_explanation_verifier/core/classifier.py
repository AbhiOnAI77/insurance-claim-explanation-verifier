"""SHA-256 verified XGBoost hallucination classifier with exact pure-Python tree fallback."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from claim_explanation_verifier.core.config import (
    DEFAULT_MODEL_DIR,
    FEATURE_ORDER,
)

try:
    from xgboost import DMatrix, XGBClassifier

    _HAS_XGBOOST = True
except ImportError:  # pragma: no cover - exercised on CPU environments without xgboost wheel
    DMatrix = None
    XGBClassifier = None
    _HAS_XGBOOST = False


def sha256_of(path: Path | str) -> str:
    """Compute hex SHA-256 checksum of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_base_score(raw_value: Any) -> float:
    """Parse XGBoost JSON base_score (e.g. '0.5' or '[5E-1]')."""
    if isinstance(raw_value, (int, float)):
        return float(raw_value)
    text = str(raw_value).strip().strip("[]")
    if "," in text:
        text = text.split(",")[0].strip()
    return float(text)


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


@dataclass(frozen=True)
class _ParsedTree:
    left_children: Tuple[int, ...]
    right_children: Tuple[int, ...]
    split_indices: Tuple[int, ...]
    split_conditions: Tuple[float, ...]
    default_left: Tuple[bool, ...]
    base_weights: Tuple[float, ...]
    node_values: Tuple[float, ...]


class PurePythonXGBoostModel:
    """Exact pure-Python evaluator for XGBoost JSON `gbtree` binary:logistic models.

    Evaluates all trees directly from the exported XGBoost JSON artifact:
    - numeric split rule: `val < split_condition`
    - missing/NaN routing via `default_left`
    - leaf values read from `base_weights`
    - base margin `log(base_score / (1 - base_score))`
    - probability via `sigmoid(margin)`
    - path-delta (Saabas) per-feature contributions summing to `margin - expected_margin`
    """

    def __init__(self, model_path: Path | str) -> None:
        self.model_path = Path(model_path)
        payload = json.loads(self.model_path.read_text(encoding="utf-8"))
        learner = payload["learner"]
        params = learner["learner_model_param"]

        self.objective: str = str(learner.get("objective", {}).get("name", "binary:logistic"))
        self.base_score: float = _parse_base_score(params.get("base_score", 0.5))
        if self.objective == "binary:logistic":
            clipped = min(max(self.base_score, 1e-12), 1.0 - 1e-12)
            self.base_margin: float = math.log(clipped / (1.0 - clipped))
        else:
            self.base_margin = self.base_score

        self.feature_names: List[str] = list(learner.get("feature_names") or FEATURE_ORDER)
        self.n_features: int = int(params.get("num_feature", len(self.feature_names)))

        raw_trees = learner["gradient_booster"]["model"]["trees"]
        self.trees: List[_ParsedTree] = [self._parse_tree(t) for t in raw_trees]

    @staticmethod
    def _parse_tree(tree_dict: Mapping[str, Any]) -> _ParsedTree:
        left = tuple(int(x) for x in tree_dict["left_children"])
        right = tuple(int(x) for x in tree_dict["right_children"])
        split_idx = tuple(int(x) for x in tree_dict["split_indices"])
        split_cond = tuple(float(x) for x in tree_dict["split_conditions"])
        default_left = tuple(bool(int(x)) for x in tree_dict["default_left"])
        base_weights = tuple(float(x) for x in tree_dict["base_weights"])
        sum_hessian = [float(x) for x in tree_dict.get("sum_hessian", [1.0] * len(left))]

        # Compute exact bottom-up expected leaf value per node for path-delta contributions.
        # In XGBoost JSON, leaf base_weights are already learning-rate scaled, whereas
        # internal base_weights are unscaled, so bottom-up hessian weighting keeps scale exact.
        n_nodes = len(left)
        node_vals = [0.0] * n_nodes
        for idx in range(n_nodes - 1, -1, -1):
            lc = left[idx]
            if lc == -1:
                node_vals[idx] = base_weights[idx]
            else:
                rc = right[idx]
                hl = max(sum_hessian[lc], 0.0)
                hr = max(sum_hessian[rc], 0.0)
                denom = hl + hr
                if denom > 0.0:
                    node_vals[idx] = (node_vals[lc] * hl + node_vals[rc] * hr) / denom
                else:
                    node_vals[idx] = 0.5 * (node_vals[lc] + node_vals[rc])

        return _ParsedTree(
            left_children=left,
            right_children=right,
            split_indices=split_idx,
            split_conditions=split_cond,
            default_left=default_left,
            base_weights=base_weights,
            node_values=tuple(node_vals),
        )

    @property
    def n_trees(self) -> int:
        return len(self.trees)

    def _row_to_array(self, row: Sequence[float]) -> List[float]:
        arr = [float(v) if v is not None else float("nan") for v in row]
        if len(arr) != self.n_features:
            raise ValueError(f"Expected {self.n_features} features, got {len(arr)}")
        return arr

    def _eval_single(self, row: Sequence[float]) -> Tuple[float, List[float]]:
        vals = self._row_to_array(row)
        margin = self.base_margin
        contribs = [0.0] * self.n_features
        expected_bias = self.base_margin

        for tree in self.trees:
            node = 0
            expected_bias += tree.node_values[0]
            while True:
                lc = tree.left_children[node]
                if lc == -1:
                    margin += tree.base_weights[node]
                    break
                f_idx = tree.split_indices[node]
                v = vals[f_idx]
                if math.isnan(v):
                    nxt = lc if tree.default_left[node] else tree.right_children[node]
                elif v < tree.split_conditions[node]:
                    nxt = lc
                else:
                    nxt = tree.right_children[node]
                contribs[f_idx] += tree.node_values[nxt] - tree.node_values[node]
                node = nxt

        contribs.append(expected_bias)
        return margin, contribs

    def predict_margin(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.array([self._eval_single(row)[0] for row in arr], dtype=float)

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        margins = self.predict_margin(X)
        p1 = np.array([_sigmoid(float(m)) for m in margins], dtype=float)
        return np.column_stack([1.0 - p1, p1])

    def predict_contribs(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Return (n_samples, n_features + 1) path-delta feature attributions + bias."""
        arr = np.asarray(X, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return np.array([self._eval_single(row)[1] for row in arr], dtype=float)


class HallucinationClassifier:
    """SHA-256 verified wrapper around the exported 17-feature XGBoost classifier."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        verify_checksum: bool = True,
        force_pure_python: bool = False,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.card_path = self.model_dir / "model_card.json"
        if not self.card_path.is_file():
            raise FileNotFoundError(f"Model card not found: {self.card_path}")

        self.card: Dict[str, Any] = json.loads(self.card_path.read_text(encoding="utf-8"))
        self.model_path = self.model_dir / self.card["model_file"]
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.actual_sha256 = sha256_of(self.model_path)
        self.expected_sha256 = str(self.card.get("model_sha256", ""))
        if verify_checksum and self.expected_sha256 and self.actual_sha256 != self.expected_sha256:
            raise ValueError(
                f"SHA-256 checksum mismatch for {self.model_path.name}: "
                f"expected {self.expected_sha256}, got {self.actual_sha256}"
            )

        self.features: List[str] = list(self.card.get("features") or FEATURE_ORDER)
        self.thresholds: Dict[str, float] = {
            k: float(v) for k, v in self.card.get("thresholds", {}).items()
        }

        self._xgb_model: Any = None
        self._pure_model: PurePythonXGBoostModel | None = None

        if _HAS_XGBOOST and not force_pure_python:
            clf = XGBClassifier()
            clf.load_model(str(self.model_path))
            self._xgb_model = clf
            self.runtime_engine = "xgboost"
        else:
            self._pure_model = PurePythonXGBoostModel(self.model_path)
            self.runtime_engine = "pure_python_xgboost"

    def _to_frame(self, features: Mapping[str, float] | pd.DataFrame) -> pd.DataFrame:
        if isinstance(features, pd.DataFrame):
            return features[self.features].astype(float)
        row = [float(features.get(f, np.nan)) for f in self.features]
        return pd.DataFrame([row], columns=self.features, dtype=float)

    def predict_proba(self, features: Mapping[str, float] | pd.DataFrame) -> float:
        """Predict calibrated probability that the claim explanation is hallucinated."""
        X = self._to_frame(features)
        if self._xgb_model is not None:
            return float(self._xgb_model.predict_proba(X)[0, 1])
        assert self._pure_model is not None
        return float(self._pure_model.predict_proba(X)[0, 1])

    def predict_proba_batch(self, X: pd.DataFrame) -> np.ndarray:
        """Predict hallucination probabilities for a batch DataFrame."""
        df = X[self.features].astype(float)
        if self._xgb_model is not None:
            return np.asarray(self._xgb_model.predict_proba(df)[:, 1], dtype=float)
        assert self._pure_model is not None
        return np.asarray(self._pure_model.predict_proba(df)[:, 1], dtype=float)

    def explain(
        self, features: Mapping[str, float] | pd.DataFrame
    ) -> List[Tuple[str, float, float]]:
        """Return per-feature log-odds attributions sorted by |contribution| descending.

        Each tuple is `(feature_name, log_odds_contribution, feature_value)`.
        Uses exact TreeSHAP via XGBoost when installed, or exact path-delta contributions
        from `PurePythonXGBoostModel` when running without the xgboost wheel.
        """
        X = self._to_frame(features)
        if self._xgb_model is not None and DMatrix is not None:
            contrib = self._xgb_model.get_booster().predict(
                DMatrix(X), pred_contribs=True
            )[0][:-1]
        else:
            assert self._pure_model is not None
            contrib = self._pure_model.predict_contribs(X)[0][:-1]

        order = np.argsort(-np.abs(contrib))
        return [
            (self.features[i], float(contrib[i]), float(X.iloc[0, i]))
            for i in order
        ]
