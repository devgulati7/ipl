"""Baseline direct match-winner classifier. COMPARISON ONLY — never the primary.  [spec 1, 7]

Two uses:
    * a baseline the simulator must beat
    * a sanity cross-check: if simulator pre-match probs diverge wildly from
      this, that is a BUG SIGNAL — investigate, do not paper over (spec 1)
"""
from __future__ import annotations

from dataclasses import dataclass

STATUS = "stub"


@dataclass
class MatchModel:
    kind: str = "logistic"
    features: str = "roster"     # team_name_only | roster | roster+state

    def fit(self, X, y, seed: int) -> "MatchModel":
        raise NotImplementedError("Phase 3")

    def predict_proba(self, X):
        raise NotImplementedError("Phase 3")
