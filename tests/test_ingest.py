"""Phase 1 data invariants. Skips cleanly if `make ingest` hasn't run."""
import pandas as pd
import pytest

from src.config import REPO_ROOT

INTERIM = REPO_ROOT / "data" / "interim"
LOCKBOX = REPO_ROOT / "data" / "LOCKBOX"

pytestmark = pytest.mark.skipif(
    not (INTERIM / "matches.parquet").exists(),
    reason="run `python make.py ingest` first",
)


@pytest.fixture(scope="module")
def frames():
    return {
        "m": pd.read_parquet(INTERIM / "matches.parquet"),
        "d": pd.read_parquet(INTERIM / "deliveries.parquet"),
        "lm": pd.read_parquet(LOCKBOX / "matches.parquet"),
        "ld": pd.read_parquet(LOCKBOX / "deliveries.parquet"),
    }


def test_lockbox_is_disjoint_from_open(frames):
    m, lm, d, ld = frames["m"], frames["lm"], frames["d"], frames["ld"]
    assert set(m["season"]) & set(lm["season"]) == set()
    assert set(m["match_id"]) & set(lm["match_id"]) == set()
    assert set(d["match_id"]) <= set(m["match_id"])
    assert set(ld["match_id"]) <= set(lm["match_id"])


def test_open_data_stops_before_lockbox_seasons(frames):
    assert frames["m"]["season"].max() <= min(frames["lm"]["season"])


def test_deliveries_are_ordered_within_each_match(frames):
    d = frames["d"]
    cols = ["innings_index", "over", "ball_in_over"]
    # sample 40 matches; each match's rows must already be in ball order
    for mid in d["match_id"].drop_duplicates().sample(40, random_state=0):
        sub = d.loc[d["match_id"] == mid, cols].reset_index(drop=True)
        assert sub.equals(sub.sort_values(cols, kind="stable").reset_index(drop=True))


def test_matches_are_in_date_order(frames):
    dates = frames["m"]["date"]
    assert list(dates) == sorted(dates)


def test_every_match_has_two_known_teams(frames):
    from src.config import load_yaml
    t = load_yaml("team_aliases")
    known = set(t["current"]) | set(t["defunct"])
    m = frames["m"]
    assert m["team_a"].isin(known).all()
    assert m["team_b"].isin(known).all()


def test_run_margin_reconciles_except_for_dls(frames):
    m, d = frames["m"], frames["d"]
    s = d.groupby(["match_id", "innings_index"])["runs_total"].sum()
    mism = 0
    for mid, r in m.set_index("match_id").iterrows():
        if r["result"] != "normal" or r["n_innings"] != 2 or not (r["win_by_runs"] > 0):
            continue
        if (mid, 0) in s and (mid, 1) in s and (s[(mid, 0)] - s[(mid, 1)]) != r["win_by_runs"]:
            assert r["is_dl"], f"{mid}: margin mismatch on a non-DLS match"
            mism += 1
    assert mism < 20  # a handful of DLS matches, nothing more
