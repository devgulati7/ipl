"""Feature-layer contract tests."""
import numpy as np
import pytest

from src import features
from src.features import FEATURE_COLUMNS, assemble_features


def test_outcome_classes_are_canonical_and_stable():
    assert features.OUTCOME_CLASSES == [
        "0", "1", "2", "3", "4", "6", "wicket", "wide", "no_ball"
    ]


def test_phases_partition_the_20_overs():
    covered = set()
    for rng in features.PHASES.values():
        covered |= set(rng)
    assert covered == set(range(20))


def test_assemble_features_shape_and_order():
    ctx = {"innings_no": [1, 2], "over": [0, 15], "ball_in_over": [1, 3],
           "balls_bowled": [0, 90], "wickets_fallen": [0, 4],
           "current_score": [0, 110], "is_neutral_venue": [0, 1],
           "target": [0, 180], "batter_sr": [1.2, 1.4], "batter_wkt": [.04, .05],
           "bowler_econ": [1.2, 1.3], "bowler_wkt": [.04, .04]}
    X = assemble_features(ctx)
    assert X.shape == (2, len(FEATURE_COLUMNS))
    col = {c: i for i, c in enumerate(FEATURE_COLUMNS)}
    assert X[0, col["is_powerplay"]] == 1 and X[1, col["is_death"]] == 1
    assert X[0, col["is_chase"]] == 0 and X[1, col["is_chase"]] == 1
    assert X[1, col["runs_required"]] == 70          # 180 - 110
    assert X[0, col["run_rate"]] == 0                # no balls bowled yet


def test_run_rate_never_explodes_on_zero_balls():
    ctx = {"innings_no": 1, "over": 0, "ball_in_over": 2, "balls_bowled": 0,
           "wickets_fallen": 0, "current_score": 1, "is_neutral_venue": 0,
           "target": 0, "batter_sr": 1.2, "batter_wkt": .04,
           "bowler_econ": 1.2, "bowler_wkt": .04}
    X = assemble_features(ctx)
    assert np.isfinite(X).all()
    assert X[0, FEATURE_COLUMNS.index("run_rate")] == 0.0


def test_ball_outcome_labels_priority():
    import pandas as pd
    d = pd.DataFrame({
        "runs_batter": [0, 1, 5, 4, 0, 0],
        "is_noball":   [0, 0, 0, 0, 1, 0],
        "is_wide":     [0, 0, 0, 0, 0, 1],
        "is_wicket":   [0, 0, 0, 1, 1, 0],
    }).astype({"is_noball": bool, "is_wide": bool, "is_wicket": bool})
    got = list(features.ball_outcome_labels(d))
    assert got == ["0", "1", "4", "wicket", "wicket", "wide"]


@pytest.mark.skipif(
    not (features.__file__ and __import__("pathlib").Path(
        features.__file__).parent.parent.joinpath(
        "data/interim/deliveries.parquet").exists()),
    reason="run ingest first")
def test_build_table_is_leakage_safe_shape_and_no_nans():
    import pandas as pd
    from src.config import REPO_ROOT, load_config
    from src.ratings import RatingEngine

    cfg = load_config()
    d = pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "deliveries.parquet")
    m = pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "matches.parquet")
    d = d.merge(m[["match_id", "season"]], on="match_id")
    d = d[d["season"].between(2016, 2018) & (d["innings_index"] < 2)]
    re = RatingEngine(200.0, 3.0).fit_chronological(d)
    X, y, meta = features.build_table(d, re, m)
    assert list(X.columns) == FEATURE_COLUMNS
    assert not np.isnan(X.to_numpy()).any()
    assert set(np.unique(y)).issubset(set(range(9)))
    assert (X["balls_bowled"] <= 120).all() and (X["wickets_fallen"] <= 9).all()
