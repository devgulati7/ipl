"""Simulator invariants (spec 6)."""
import numpy as np
import pytest

from src import simulator as sim


def test_simconfig_defaults_match_spec():
    c = sim.SimConfig()
    assert c.n_sims >= 10_000
    assert c.super_over is True and c.impact_player is True


def test_bowler_schedule_respects_quota_and_no_consecutive():
    sched = sim.bowler_schedule(["a", "b", "c", "d", "e"], n_overs=20)
    assert len(sched) == 20
    assert all(sched[i] != sched[i + 1] for i in range(19)), "consecutive overs"
    from collections import Counter
    assert max(Counter(sched).values()) <= 4, "a bowler exceeded 4 overs"


def test_bowler_schedule_handles_thin_attack():
    sched = sim.bowler_schedule(["a", "b", "c"], n_overs=20)
    assert len(sched) == 20
    assert all(sched[i] != sched[i + 1] for i in range(19))


# ----- end-to-end invariants (need a trained model + ratings + data) ----------
pytestmark_data = pytest.mark.skipif(
    not __import__("pathlib").Path("data/interim/deliveries.parquet").exists(),
    reason="run `python make.py ingest` first")


@pytest.fixture(scope="module")
def trained():
    from src.config import load_config
    from src import evaluate as ev
    cfg = load_config()
    matches = ev.load_matches(cfg)
    sp = ev.resolve_split(cfg, sorted(matches["season"].unique()))
    re, bm, m, d = ev.train_mvp(cfg, sp.train_seasons)
    return cfg, re, bm, matches, ev._flags(cfg)


@pytestmark_data
def test_first_ball_win_prob_near_50_for_mirror_teams(trained):
    cfg, re, bm, matches, flags = trained
    order = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K"]
    bowlers = ["P", "Q", "R", "S", "T", "U"]
    setup = sim.MatchSetup(
        season=2024, is_neutral_venue=False,
        first=sim.TeamSetup(order, bowlers),
        second=sim.TeamSetup(order, bowlers),
        a_bats_first=True)
    res = sim.simulate_match(setup, bm, re, sim.SimConfig(n_sims=4000), seed=1, flags=flags)
    # identical unknown teams -> only the bat-first/chase asymmetry remains
    assert 0.40 < res.p_team_a_wins < 0.60


@pytestmark_data
def test_first_innings_score_is_realistic(trained):
    cfg, re, bm, matches, flags = trained
    order = [f"b{i}" for i in range(11)]
    setup = sim.MatchSetup(2024, False, sim.TeamSetup(order, [f"x{i}" for i in range(6)]),
                           sim.TeamSetup(order, [f"y{i}" for i in range(6)]), True)
    res = sim.simulate_match(setup, bm, re, sim.SimConfig(n_sims=3000), seed=2, flags=flags)
    med = float(np.median(res.innings1_scores))
    assert 120 <= med <= 200, f"median first-innings score {med} out of range"
    assert res.innings1_scores.min() >= 0


@pytestmark_data
def test_simulator_is_deterministic(trained):
    cfg, re, bm, matches, flags = trained
    order = [f"b{i}" for i in range(11)]
    s = sim.MatchSetup(2024, False, sim.TeamSetup(order, [f"x{i}" for i in range(6)]),
                       sim.TeamSetup(order, [f"y{i}" for i in range(6)]), True)
    a = sim.simulate_match(s, bm, re, sim.SimConfig(n_sims=2000), seed=7, flags=flags)
    b = sim.simulate_match(s, bm, re, sim.SimConfig(n_sims=2000), seed=7, flags=flags)
    assert a.p_team_a_wins == b.p_team_a_wins
