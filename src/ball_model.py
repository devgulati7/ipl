"""Multiclass next-ball outcome model.  [spec 5]

MVP: standardised multinomial logistic regression over features.FEATURE_COLUMNS,
predicting a distribution over features.OUTCOME_CLASSES. Outputs are used raw for
the first end-to-end number; calibration (isotonic/Platt) is a loop step once we
have measured the miscalibration.

Progression (later): gradient boosting, then embeddings only if boosting
plateaus.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .features import FEATURE_COLUMNS, OUTCOME_CLASSES

STATUS = "implemented"


@dataclass
class BallModel:
    kind: str = "logistic"
    per_innings: str = "pooled"
    calibration: str = "none"
    params: dict = field(default_factory=dict)

    classes_ = tuple(OUTCOME_CLASSES)
    feature_names_ = tuple(FEATURE_COLUMNS)

    _pipe: object = None

    def fit(self, X, y_ix, seed: int) -> "BallModel":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        X = np.asarray(X, dtype=float)
        y_ix = np.asarray(y_ix)
        if self.kind == "gbm":
            return self._fit_gbm(X, y_ix, seed)
        if self.kind != "logistic":
            raise NotImplementedError(f"ball_model.kind={self.kind!r} lands later")
        p = self.params
        self._pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=p.get("C", 1.0), max_iter=p.get("max_iter", 500),
                solver="lbfgs", random_state=seed),
        )
        self._pipe.fit(X, np.asarray(y_ix))
        self._fitted_classes = list(self._pipe.classes_)
        # cache raw params for a numpy-only fast path (skips sklearn's per-call
        # validation overhead — ~3x faster in the simulator's inner loop)
        sc = self._pipe.named_steps["standardscaler"]
        lr = self._pipe.named_steps["logisticregression"]
        self._mean = sc.mean_.astype(float)
        self._scale = sc.scale_.astype(float)
        coef, intercept = lr.coef_.astype(float), lr.intercept_.astype(float)
        if coef.shape[0] == 1:                 # binary edge case -> expand
            coef = np.vstack([-coef[0], coef[0]])
            intercept = np.array([-intercept[0], intercept[0]])
        # remap rows to OUTCOME_CLASSES order
        k = len(OUTCOME_CLASSES)
        self._coef = np.zeros((k, coef.shape[1]))
        self._intercept = np.zeros(k)
        for j, cls in enumerate(self._fitted_classes):
            self._coef[int(cls)] = coef[j]
            self._intercept[int(cls)] = intercept[j]
        return self

    def predict_proba_fast(self, X) -> np.ndarray:
        """Numpy-only multinomial softmax in OUTCOME_CLASSES order. Same result
        as predict_proba (within fp tolerance); used in the simulator hot loop."""
        if self.kind == "gbm":
            return self.predict_proba(X)
        Z = (np.asarray(X, dtype=float) - self._mean) / self._scale
        logits = Z @ self._coef.T + self._intercept
        logits -= logits.max(axis=1, keepdims=True)
        np.exp(logits, out=logits)
        return logits / logits.sum(axis=1, keepdims=True)

    def _fit_gbm(self, X, y_ix, seed: int) -> "BallModel":
        from lightgbm import LGBMClassifier

        p = self.params
        self._gbm = LGBMClassifier(
            objective="multiclass", num_class=len(OUTCOME_CLASSES),
            n_estimators=p.get("n_estimators", 300),
            learning_rate=p.get("learning_rate", 0.05),
            num_leaves=p.get("num_leaves", 31),
            max_depth=p.get("max_depth", -1),
            min_child_samples=p.get("min_child_samples", 40),
            subsample=p.get("subsample", 0.8), subsample_freq=1,
            colsample_bytree=p.get("colsample_bytree", 0.8),
            random_state=seed, n_jobs=-1, verbose=-1)
        self._gbm.fit(X, y_ix)
        self._fitted_classes = list(self._gbm.classes_)
        return self

    def predict_proba(self, X) -> np.ndarray:
        """-> (n, 9) in OUTCOME_CLASSES order, rows sum to 1."""
        X = np.asarray(X, dtype=float)
        if self.kind == "gbm":
            raw = self._gbm.predict_proba(X)
        elif self._pipe is not None:
            raw = self._pipe.predict_proba(X)
        else:
            raise RuntimeError("BallModel not fitted")
        out = np.zeros((raw.shape[0], len(OUTCOME_CLASSES)))
        for j, cls in enumerate(self._fitted_classes):
            out[:, int(cls)] = raw[:, j]
        return out

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def load(cls, path) -> "BallModel":
        with open(path, "rb") as fh:
            return pickle.load(fh)


class PerInningsBallModel:
    """Two BallModels, one per innings (spec 8 idea #9). Routes on the
    `innings2` feature column. Same interface as BallModel so the harness and
    the simulator use it transchangeably."""

    classes_ = tuple(OUTCOME_CLASSES)

    def __init__(self, kind: str, params: dict, innings2_col: int):
        self.kind = kind
        self._i2 = innings2_col
        self.m1 = BallModel(kind=kind, params=params)
        self.m2 = BallModel(kind=kind, params=params)

    def fit(self, X, y_ix, seed: int) -> "PerInningsBallModel":
        X = np.asarray(X, dtype=float)
        y_ix = np.asarray(y_ix)
        mask2 = X[:, self._i2] > 0.5
        self.m1.fit(X[~mask2], y_ix[~mask2], seed)
        self.m2.fit(X[mask2], y_ix[mask2], seed)
        return self

    def _route(self, X, method: str) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        mask2 = X[:, self._i2] > 0.5
        out = np.zeros((X.shape[0], len(OUTCOME_CLASSES)))
        if (~mask2).any():
            out[~mask2] = getattr(self.m1, method)(X[~mask2])
        if mask2.any():
            out[mask2] = getattr(self.m2, method)(X[mask2])
        return out

    def predict_proba(self, X) -> np.ndarray:
        return self._route(X, "predict_proba")

    def predict_proba_fast(self, X) -> np.ndarray:
        return self._route(X, "predict_proba_fast")
