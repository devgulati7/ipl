"""Probability calibration + drift monitoring.  [spec 5, 10]

Calibration: isotonic or Platt on a held-out slice when raw outputs are
miscalibrated. A ball model 3% miscalibrated compounds over 240 simulated
deliveries.

Drift (spec 10): warn when rolling 20-match log loss exceeds validation log loss
by more than the bootstrap CI, when calibration error crosses threshold, or when
an unusual number of unknown players appears. Post-auction drift is expected —
say so in the warning.
"""
from __future__ import annotations

from dataclasses import dataclass

STATUS = "stub"


@dataclass
class Calibrator:
    method: str = "isotonic"     # isotonic | platt | none

    def fit(self, proba, y_true_idx) -> "Calibrator":
        raise NotImplementedError("Phase 4")

    def transform(self, proba):
        raise NotImplementedError("Phase 4")


def drift_report(recent_predictions, validation_logloss: float,
                 bootstrap_ci: float, cfg: dict) -> dict:
    """Fire warnings when the live model drifts from validation behaviour (spec 10).

    recent_predictions: list of dicts with p_a, actual_winner, team_a, and
    optionally n_unknown_players.
    """
    import numpy as np

    from .evaluate import expected_calibration_error, log_loss_binary

    done = [r for r in recent_predictions if r.get("actual_winner") and "p_a" in r]
    w = cfg["drift"]["rolling_window_matches"]
    recent = done[-w:]
    out = {"n_recent": len(recent), "warnings": []}
    if len(recent) < max(5, w // 2):
        out["warnings"].append(f"only {len(recent)} completed predictions — "
                               "not enough to judge drift yet")
        return out

    p = np.clip([r["p_a"] for r in recent], 1e-4, 1 - 1e-4)
    y = np.array([1 if r["actual_winner"] == r["team_a"] else 0 for r in recent])
    roll_ll = log_loss_binary(y, p)
    ece = expected_calibration_error(y, p)
    out["rolling_logloss"] = float(roll_ll)
    out["rolling_ece"] = float(ece)

    if roll_ll > validation_logloss + bootstrap_ci:
        out["warnings"].append(
            f"rolling {w}-match log loss {roll_ll:.3f} exceeds validation "
            f"{validation_logloss:.3f} by more than the bootstrap CI ({bootstrap_ci:.3f}) "
            "- model may be stale. Drift right after an auction is expected and "
            "normal; otherwise investigate.")
    if ece > cfg["drift"]["calibration_error_threshold"]:
        out["warnings"].append(
            f"calibration error {ece:.3f} over threshold "
            f"{cfg['drift']['calibration_error_threshold']}")
    unk = np.mean([r.get("n_unknown_players", 0) for r in recent])
    if unk > 3:
        out["warnings"].append(
            f"avg {unk:.1f} unknown players per match - roster churn the ratings "
            "have not caught up with (post-auction expected)")
    return out
