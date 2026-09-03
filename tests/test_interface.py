"""Phase 5 — predict / update / scorecard / drift."""
import json

import numpy as np
import pytest

from src import update
from src.config import REPO_ROOT, load_config

INTERIM = REPO_ROOT / "data" / "interim" / "matches.parquet"
needs_data = pytest.mark.skipif(not INTERIM.exists(), reason="run ingest first")


# ---- validation ------------------------------------------------------------
def test_validate_match_rejects_garbage():
    errs = update.validate_match({"info": {"match_type": "ODI"}, "innings": []})
    assert any("T20" in e for e in errs)
    assert any("innings" in e for e in errs)


@needs_data
def test_validate_match_accepts_a_real_cricsheet_file():
    import glob
    f = sorted(glob.glob(str(REPO_ROOT / "data" / "raw" / "ipl_json" / "*.json")))[0]
    assert update.validate_match(json.load(open(f))) == []


# ---- prediction logging + scorecard ---------------------------------------
def test_log_predict_record_outcome_and_scorecard(tmp_path):
    p = tmp_path / "predictions.jsonl"
    for i in range(8):
        update.log_prediction({"match_id": f"m{i}", "team_a": "A", "team_b": "B",
                               "p_a": 0.6 if i % 2 else 0.3}, path=p)
    # A wins the ones we favoured A, loses the others -> well calibrated-ish
    for i in range(8):
        update.record_outcome(f"m{i}", "A" if i % 2 else "B", path=p)
    out = update.scorecard(path=p)
    assert "8 completed predictions" in out
    assert "log loss" in out and "reliability" in out


def test_scorecard_handles_empty(tmp_path):
    assert "no predictions" in update.scorecard(path=tmp_path / "none.jsonl").lower()


def test_record_outcome_targets_pending_only(tmp_path):
    p = tmp_path / "p.jsonl"
    update.log_prediction({"match_id": "x", "team_a": "A", "team_b": "B", "p_a": 0.5}, path=p)
    assert update.record_outcome("x", "A", path=p) is True
    assert update.record_outcome("x", "A", path=p) is False   # already resolved


# ---- drift ----------------------------------------------------------------
def test_drift_report_flags_insufficient_data():
    r = update.__dict__  # noqa
    from src.calibrate import drift_report
    out = drift_report([], validation_logloss=0.66, bootstrap_ci=0.02, cfg=load_config())
    assert any("not enough" in w for w in out["warnings"])


def test_drift_report_flags_stale_model():
    from src.calibrate import drift_report
    recs = [{"p_a": 0.9, "actual_winner": "B", "team_a": "A", "team_b": "B"}
            for _ in range(20)]                      # confidently, consistently wrong
    out = drift_report(recs, validation_logloss=0.66, bootstrap_ci=0.02,
                       cfg=load_config())
    assert any("log loss" in w for w in out["warnings"])


# ---- end-to-end predict --------------------------------------------------
@needs_data
def test_predict_end_to_end_and_report_shape():
    from src.predict import format_report, predict

    fx = json.load(open(REPO_ROOT / "fixtures" / "example.json"))
    r = predict(fx, load_config(), n_sims=200)
    assert 0.0 <= r["p_a"] <= 1.0
    assert abs(r["p_a"] + r["p_b"] - 1.0) < 1e-9
    assert set(r["next_ball"]) == {"0", "1", "2", "3", "4", "6", "wicket", "wide", "no_ball"}
    assert abs(sum(r["next_ball"].values()) - 1.0) < 1e-6
    rep = format_report(r)
    for section in ["MATCH PREDICTION", "PROJECTED SCORE", "NEXT BALL", "CONFIDENCE"]:
        assert section in rep
    # every report carries an explicit uncertainty statement (spec §9)
    assert ("does NOT beat a coin flip" in rep) or ("probability, not a forecast" in rep)


def test_resolve_batting_first():
    from src.predict import _resolve_batting_first
    fx = {"team_a": "A", "team_b": "B", "toss_winner": "B", "toss_decision": "bat"}
    assert _resolve_batting_first(fx) == ("B", "A")
    fx["toss_decision"] = "field"
    assert _resolve_batting_first(fx) == ("A", "B")
