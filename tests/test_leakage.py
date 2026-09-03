"""R1 enforcement — the leakage test (spec 7).

Take a match M, build its feature vectors. Corrupt every delivery dated after M
(randomise numeric fields, shuffle outcomes), rebuild. M's feature rows MUST be
byte-identical — any feature that moves depends on the future.
"""
import numpy as np
import pytest

from src import features
from src.config import REPO_ROOT, load_config

INTERIM = REPO_ROOT / "data" / "interim" / "deliveries.parquet"
pytestmark = pytest.mark.skipif(not INTERIM.exists(), reason="run `python make.py ingest` first")


def corrupt_future(records, cutoff_idx, seed=0):
    rng = np.random.default_rng(seed)
    out = [dict(r) for r in records]
    for r in out[cutoff_idx:]:
        for k, v in r.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                r[k] = float(rng.random())
    return out


def test_corrupt_future_leaves_past_untouched():
    recs = [{"runs": i, "wkt": 0} for i in range(10)]
    c = corrupt_future(recs, cutoff_idx=5, seed=1)
    assert c[:5] == recs[:5] and c[5:] != recs[5:]


def test_phase_helper_is_pure():
    assert features.phase_of_over(0) == "powerplay"
    assert features.phase_of_over(10) == "middle"
    assert features.phase_of_over(19) == "death"


@pytest.fixture(scope="module")
def data():
    import pandas as pd
    cfg = load_config()
    d = pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "deliveries.parquet")
    m = pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "matches.parquet")
    d = d.merge(m[["match_id", "season", "date"]], on="match_id", how="left")
    d = d[d["season"].between(2016, 2019) & (d["innings_index"] < 2)].copy()
    return d, m


def test_no_feature_depends_on_the_future(data):
    import pandas as pd
    from src.ratings import RatingEngine

    d, m = data
    d = d.sort_values(["date", "match_id", "innings_index", "over", "ball_in_over"])
    d = d.reset_index(drop=True)
    # pick a target match roughly in the middle of the last season
    target_mid = d[d["season"] == 2019]["match_id"].iloc[len(d[d.season == 2019]) // 200]
    cut_date = str(m.set_index("match_id").loc[target_mid, "date"])  # ISO -> lexical

    def build(frame):
        re = RatingEngine(200.0, 3.0).fit_chronological(frame)
        X, y, meta = features.build_table(frame, re, m)
        keep = meta["match_id"].to_numpy() == target_mid
        return X.to_numpy()[keep], y[keep]

    X1, y1 = build(d)

    d2 = d.copy()
    fut = d2["date"].astype(str).to_numpy() > cut_date
    rng = np.random.default_rng(0)
    for col in ["runs_batter", "runs_total", "wide_runs", "noball_runs"]:
        d2.loc[fut, col] = rng.integers(0, 7, fut.sum())
    for col in ["is_wide", "is_noball", "is_wicket", "wicket_is_runout",
                "is_legal_delivery"]:
        d2.loc[fut, col] = rng.integers(0, 2, fut.sum()).astype(bool)
    d2.loc[fut, "batter"] = "SHUFFLED"
    d2.loc[fut, "bowler"] = "SHUFFLED"

    X2, y2 = build(d2)

    assert X1.shape == X2.shape and X1.shape[0] > 50
    assert np.array_equal(y1, y2), "labels for M changed under future corruption"
    assert np.allclose(X1, X2, rtol=0, atol=0), (
        "a feature for match M changed when only future rows were corrupted "
        f"(max abs diff {np.abs(X1 - X2).max()})")
