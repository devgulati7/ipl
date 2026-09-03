"""Phase 2 — the evaluation harness. Skips cleanly if ingest hasn't run."""
import numpy as np
import pytest

from src import evaluate as ev
from src.config import REPO_ROOT, load_config
from src.features import OUTCOME_CLASSES

INTERIM = REPO_ROOT / "data" / "interim" / "matches.parquet"
pytestmark = pytest.mark.skipif(not INTERIM.exists(), reason="run `python make.py ingest` first")


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_split_puts_latest_open_season_in_validation(cfg):
    sp = ev.resolve_split(cfg, [2008, 2009, 2020, 2023, 2024])
    assert sp.validation_seasons == [2024]
    assert sp.train_seasons[-1] == 2023
    assert max(sp.train_seasons) < min(sp.validation_seasons)


def test_harness_refuses_to_load_lockbox(cfg):
    with pytest.raises(RuntimeError, match="sealed"):
        ev._dir_for("lockbox", cfg)


def test_match_baselines_return_valid_probabilities(cfg):
    m = ev.load_matches(cfg)
    sp = ev.resolve_split(cfg, sorted(m["season"].unique()))
    tr = m[m["season"].isin(sp.train_seasons)]
    va = m[m["season"].isin(sp.validation_seasons)]
    for name in ["coin_flip", "toss_winner_wins", "historical_base_rate",
                 "team_name_only_logreg"]:
        p = ev.match_baseline(name, tr, va)
        assert p.shape == (len(va),)
        assert (p >= 0).all() and (p <= 1).all()


def test_target_is_symmetric_ish(cfg):
    """team_a is cricsheet list order — arbitrary — so P(team_a wins) ~ 0.5."""
    m = ev.load_matches(cfg)
    assert 0.42 < m["target_a"].mean() < 0.58


def test_ball_baselines_sum_to_one_and_beat_uniform(cfg):
    d = ev.load_deliveries(cfg)
    sp = ev.resolve_split(cfg, sorted(d["season"].unique()))
    tr = d[d["season"].isin(sp.train_seasons)]
    va = d[d["season"].isin(sp.validation_seasons)]
    y = va["outcome_ix"].to_numpy()
    lls = {}
    for name in ["uniform", "marginal_base_rate", "phase_conditional_base_rate"]:
        P = ev.ball_baseline(name, tr, va)
        assert P.shape == (len(va), len(OUTCOME_CLASSES))
        assert np.allclose(P.sum(axis=1), 1.0)
        lls[name] = ev.log_loss(y, P)
    assert lls["marginal_base_rate"] < lls["uniform"]
    assert lls["phase_conditional_base_rate"] <= lls["marginal_base_rate"] + 1e-9


def test_run_harness_is_deterministic(cfg):
    a = ev.run_harness(split="validation")
    b = ev.run_harness(split="validation")
    assert a["match"]["coin_flip"]["log_loss"] == b["match"]["coin_flip"]["log_loss"]
    assert a["ball"]["phase_conditional_base_rate"]["log_loss"] == \
        b["ball"]["phase_conditional_base_rate"]["log_loss"]


def test_ledger_eval_counter_bumps(tmp_path, monkeypatch):
    (tmp_path / "experiments").mkdir()
    led = tmp_path / "experiments" / "LEDGER.md"
    led.write_text("head\nValidation-evaluation counter (multiple-comparisons "
                   "denominator, spec 8): **7**\ntail\n", encoding="utf-8")
    monkeypatch.setattr(ev, "REPO_ROOT", tmp_path)
    fake_cfg = {"paths": {"ledger": "experiments/LEDGER.md"}}
    assert ev.bump_validation_eval_counter(fake_cfg) == 8
    assert ev.bump_validation_eval_counter(fake_cfg, by=3) == 11
    assert "**11**" in led.read_text(encoding="utf-8")
