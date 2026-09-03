"""ball-state -> feature vector. THE SINGLE SOURCE OF TRUTH for features.  [spec 5]

Every consumer (ball_model, simulator, predict) builds features through
``assemble_features`` and nowhere else. If two code paths compute a feature
differently, that is the bug.

R1: every feature for a ball at time T is computable from information strictly
before T. Within-innings state (score, wickets, balls) is cumulative over
*earlier balls of the same innings*; player ratings are as-of-season (seasons
strictly before the match). tests/test_leakage.py enforces this by corrupting
all post-T records and asserting the vector is byte-identical.

MVP feature set. Loop ideas #1-#17 extend it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

STATUS = "implemented"

OUTCOME_CLASSES = ["0", "1", "2", "3", "4", "6", "wicket", "wide", "no_ball"]
OUTCOME_IX = {c: i for i, c in enumerate(OUTCOME_CLASSES)}

PHASES = {"powerplay": range(0, 6), "middle": range(6, 15), "death": range(15, 20)}

BALLS_PER_INNINGS = 120

BASE_FEATURE_COLUMNS = [
    "innings2",            # 0 for innings 1, 1 for innings 2
    "over",
    "ball_in_over",
    "balls_bowled",        # legal balls completed before this delivery (0..119)
    "balls_remaining",
    "wickets_fallen",
    "current_score",
    "run_rate",            # runs per over so far this innings
    "is_powerplay", "is_middle", "is_death",
    "is_neutral_venue",
    "is_chase",
    "runs_required",       # target - score (innings 2), else 0
    "required_run_rate",   # per over, else 0
    "rrr_minus_crr",
    "batter_sr", "batter_wkt",
    "bowler_econ", "bowler_wkt",
]

# Optional feature blocks toggled from configs/base.yaml `features:` — added by
# the improvement loop. Each maps a flag name -> the columns it contributes.
OPTIONAL_FEATURE_BLOCKS = {
    "batter_settling": ["batter_balls_faced", "batter_settled"],
    "bowler_workload": ["bowler_balls_bowled", "bowler_overs_left"],
    "partnership": ["partnership_runs", "partnership_balls"],
    "venue_par": ["venue_rpb"],
    "rrr_nonlinear": ["rrr_sq", "wickets_in_hand", "rrr_x_wih"],
    "home_effect": ["batting_at_home"],   # +1 batting side is home, -1 away, 0 neutral
}

DEFAULT_FLAGS = {k: False for k in OPTIONAL_FEATURE_BLOCKS}


def feature_columns(flags: dict | None = None) -> list[str]:
    flags = {**DEFAULT_FLAGS, **(flags or {})}
    cols = list(BASE_FEATURE_COLUMNS)
    for name, block in OPTIONAL_FEATURE_BLOCKS.items():
        if flags.get(name):
            cols.extend(block)
    return cols


# back-compat alias (base set)
FEATURE_COLUMNS = BASE_FEATURE_COLUMNS


def phase_of_over(over) -> str:
    o = int(over)
    for name, rng in PHASES.items():
        if o in rng:
            return name
    return "death"


def ball_outcome_labels(deliveries):
    """Canonical 9-class next-ball label for every row of a deliveries frame.

    Priority (decided once, here): wicket > wide > no_ball > runs off bat.
    A dismissal is the highest-impact event so a run-out on a no-ball or a
    stumping off a wide is 'wicket'. '5' off the bat (overthrows) folds into '4'
    (spec 1.A). Byes/leg-byes score 0 off the bat -> class '0'; their runs are
    the simulator's separate extras channel, not modelled here.
    """
    import pandas as pd

    d = deliveries
    runs = d["runs_batter"].to_numpy()
    runs = np.where(runs == 5, 4, runs)
    runs = np.clip(runs, 0, 6)
    out = pd.Series(runs.astype(str), index=d.index, dtype=object)
    out[d["is_noball"].to_numpy()] = "no_ball"
    out[d["is_wide"].to_numpy()] = "wide"
    out[d["is_wicket"].to_numpy()] = "wicket"
    return out


# --------------------------------------------------------------------------- #
# the shared assembler — build_table and the simulator both call this
# --------------------------------------------------------------------------- #
def assemble_features(ctx: dict, flags: dict | None = None) -> np.ndarray:
    """ctx: dict of equal-length (or broadcastable) arrays. Required keys:
        innings_no, over, ball_in_over, balls_bowled, wickets_fallen,
        current_score, is_neutral_venue, target, batter_sr, batter_wkt,
        bowler_econ, bowler_wkt
    Optional keys are consumed only when the matching flag is on:
        batter_settling -> batter_balls_faced
        bowler_workload -> bowler_balls_bowled
        partnership     -> partnership_runs, partnership_balls
        venue_par       -> venue_rpb
    Returns (n, len(feature_columns(flags))) in that column order.
    """
    flags = {**DEFAULT_FLAGS, **(flags or {})}
    g = {k: np.asarray(v, dtype=float) for k, v in ctx.items()}
    n = max(len(np.atleast_1d(v)) for v in g.values())
    b = lambda v: np.broadcast_to(np.atleast_1d(v), (n,)).astype(float)

    over = b(g["over"])
    balls_bowled = b(g["balls_bowled"])
    score = b(g["current_score"])
    innings_no = b(g["innings_no"])
    target = b(g.get("target", np.zeros(n)))

    balls_remaining = BALLS_PER_INNINGS - balls_bowled
    run_rate = np.where(balls_bowled > 0, score * 6.0 / np.maximum(balls_bowled, 1e-9), 0.0)

    is_pp = (over < 6).astype(float)
    is_mid = ((over >= 6) & (over < 15)).astype(float)
    is_death = (over >= 15).astype(float)

    is_chase = (innings_no >= 2).astype(float)
    runs_required = np.where(is_chase > 0, np.maximum(target - score, 0.0), 0.0)
    balls_rem_pos = np.maximum(balls_remaining, 1e-6)
    rrr = np.where(is_chase > 0, runs_required * 6.0 / balls_rem_pos, 0.0)
    crr = run_rate
    rrr_minus_crr = np.where(is_chase > 0, rrr - crr, 0.0)

    cols = {
        "innings2": (innings_no >= 2).astype(float),
        "over": over,
        "ball_in_over": b(g["ball_in_over"]),
        "balls_bowled": balls_bowled,
        "balls_remaining": balls_remaining,
        "wickets_fallen": b(g["wickets_fallen"]),
        "current_score": score,
        "run_rate": run_rate,
        "is_powerplay": is_pp, "is_middle": is_mid, "is_death": is_death,
        "is_neutral_venue": b(g.get("is_neutral_venue", np.zeros(n))),
        "is_chase": is_chase,
        "runs_required": runs_required,
        "required_run_rate": rrr,
        "rrr_minus_crr": rrr_minus_crr,
        "batter_sr": b(g["batter_sr"]), "batter_wkt": b(g["batter_wkt"]),
        "bowler_econ": b(g["bowler_econ"]), "bowler_wkt": b(g["bowler_wkt"]),
    }

    if flags.get("batter_settling"):
        bf = b(g.get("batter_balls_faced", np.zeros(n)))
        cols["batter_balls_faced"] = bf
        cols["batter_settled"] = (bf >= 10).astype(float)
    if flags.get("bowler_workload"):
        bb = b(g.get("bowler_balls_bowled", np.zeros(n)))
        cols["bowler_balls_bowled"] = bb
        cols["bowler_overs_left"] = np.clip(4.0 - np.floor(bb / 6.0), 0.0, 4.0)
    if flags.get("partnership"):
        cols["partnership_runs"] = b(g.get("partnership_runs", np.zeros(n)))
        cols["partnership_balls"] = b(g.get("partnership_balls", np.zeros(n)))
    if flags.get("venue_par"):
        cols["venue_rpb"] = b(g.get("venue_rpb", np.full(n, np.nan)))
    if flags.get("home_effect"):
        cols["batting_at_home"] = b(g.get("batting_at_home", np.zeros(n)))
    if flags.get("rrr_nonlinear"):
        wih = np.maximum(10.0 - cols["wickets_fallen"], 0.0)
        cols["rrr_sq"] = rrr ** 2
        cols["wickets_in_hand"] = wih
        cols["rrr_x_wih"] = rrr * wih

    return np.column_stack([cols[c] for c in feature_columns(flags)])


# --------------------------------------------------------------------------- #
# training feature table
# --------------------------------------------------------------------------- #
def build_table(deliveries, rating_engine, matches=None, flags=None):
    """Leakage-safe feature table for the ball model.

    deliveries: interim deliveries (innings 0/1 only) with `season` and, for
    innings 2, `target_runs`. `matches` supplies `is_neutral_venue`. `flags`
    toggles optional feature blocks (configs/base.yaml `features:`).
    Returns (X: DataFrame[feature_columns(flags)], y_ix, meta).
    """
    import pandas as pd

    flags = {**DEFAULT_FLAGS, **(flags or {})}
    d = deliveries.sort_values(
        ["match_id", "innings_index", "over", "ball_in_over"]
    ).reset_index(drop=True).copy()

    d["_legal"] = d["is_legal_delivery"].astype(int).to_numpy()
    d["_wk"] = d["is_wicket"].astype(int).to_numpy()
    grp = d.groupby(["match_id", "innings_index"], sort=False)
    # state BEFORE the current delivery = cumulative-inclusive minus this row
    d["balls_bowled"] = grp["_legal"].cumsum().to_numpy() - d["_legal"].to_numpy()
    d["current_score"] = grp["runs_total"].cumsum().to_numpy() - d["runs_total"].to_numpy()
    d["wickets_fallen"] = grp["_wk"].cumsum().to_numpy() - d["_wk"].to_numpy()

    d["phase"] = d["over"].map(phase_of_over)
    d["innings_no"] = d["innings_index"].to_numpy() + 1
    d["target"] = d.get("target_runs", pd.Series(np.nan, index=d.index)).fillna(0.0)

    # ---- optional within-innings state (leak-safe: earlier balls only) ------
    if flags.get("batter_settling"):
        bg = d.groupby(["match_id", "innings_index", "batter"], sort=False)
        d["batter_balls_faced"] = bg.cumcount().to_numpy()   # excludes current ball
    if flags.get("bowler_workload"):
        og = d.groupby(["match_id", "innings_index", "bowler"], sort=False)
        d["bowler_balls_bowled"] = (og["_legal"].cumsum().to_numpy()
                                    - d["_legal"].to_numpy())
    if flags.get("partnership"):
        # a new partnership starts after each wicket; runs/balls before this ball
        # partnership index as-of before this ball (wicket ball stays with old pair)
        d["_pk"] = grp["_wk"].cumsum().to_numpy() - d["_wk"].to_numpy()
        pg = d.groupby(["match_id", "innings_index", "_pk"], sort=False)
        d["partnership_runs"] = pg["runs_total"].cumsum().to_numpy() - d["runs_total"].to_numpy()
        d["partnership_balls"] = pg["_legal"].cumsum().to_numpy() - d["_legal"].to_numpy()

    if matches is not None and "is_neutral_venue" in matches:
        nv = matches.set_index("match_id")["is_neutral_venue"].astype(float)
        d["is_neutral_venue"] = d["match_id"].map(nv).fillna(0.0).to_numpy()
    else:
        d["is_neutral_venue"] = 0.0

    # ---- ratings merge, per season, as-of that season -----------------------
    for col in ("batter_sr", "batter_wkt", "bowler_econ", "bowler_wkt"):
        d[col] = np.nan
    for season, idx in d.groupby("season").groups.items():
        tbl = rating_engine.table_as_of(int(season)).set_index(["player", "phase"])
        sub = d.loc[idx]
        for role, keys in (("batter", ("batter_sr", "batter_wkt")),
                           ("bowler", ("bowler_econ", "bowler_wkt"))):
            merged = sub[[role, "phase"]].join(tbl, on=[role, "phase"])
            for k in keys:
                vals = pd.to_numeric(merged[k], errors="coerce").to_numpy(dtype=float)
                # fall back to league mean for players with no prior history
                miss = np.isnan(vals)
                if miss.any():
                    lm = {ph: rating_engine.league_row(ph, int(season))[k] for ph in
                          sub.loc[miss, "phase"].unique()}
                    vals[miss] = sub.loc[miss, "phase"].map(lm).to_numpy()
                d.loc[idx, k] = vals

    if flags.get("home_effect") and matches is not None and "home_a" in matches:
        mm = matches.set_index("match_id")
        home_team = np.where(mm["home_a"] > 0, mm["team_a"],
                             np.where(mm["home_a"] < 0, mm["team_b"], None))
        ht = pd.Series(home_team, index=mm.index)
        d["_home_team"] = d["match_id"].map(ht)
        d["batting_at_home"] = np.where(d["_home_team"].isna(), 0.0,
                                        np.where(d["batting_team"] == d["_home_team"],
                                                 1.0, -1.0))

    if flags.get("venue_par"):
        if matches is not None and "venue" in matches:
            vmap = matches.set_index("match_id")["venue"]
            d["venue"] = d["match_id"].map(vmap)
        rpb = []
        for season, sub in d.groupby("season"):
            vt = rating_engine.venue_rpb_as_of(int(season))
            lg = rating_engine.league_row("middle", int(season))
            default = (lg["batter_sr"] + lg["bowler_econ"]) / 2
            rpb.append(sub["venue"].map(vt).fillna(default).rename("venue_rpb"))
        d["venue_rpb"] = pd.concat(rpb).reindex(d.index)

    ctx = {
        "innings_no": d["innings_no"].to_numpy(),
        "over": d["over"].to_numpy(),
        "ball_in_over": d["ball_in_over"].to_numpy(),
        "balls_bowled": d["balls_bowled"].to_numpy(),
        "wickets_fallen": d["wickets_fallen"].to_numpy(),
        "current_score": d["current_score"].to_numpy(),
        "is_neutral_venue": d["is_neutral_venue"].to_numpy(),
        "target": d["target"].to_numpy(),
        "batter_sr": d["batter_sr"].to_numpy(),
        "batter_wkt": d["batter_wkt"].to_numpy(),
        "bowler_econ": d["bowler_econ"].to_numpy(),
        "bowler_wkt": d["bowler_wkt"].to_numpy(),
    }
    for opt in ("batter_balls_faced", "bowler_balls_bowled", "partnership_runs",
                "partnership_balls", "venue_rpb", "batting_at_home"):
        if opt in d:
            ctx[opt] = d[opt].to_numpy(dtype=float)
    X = pd.DataFrame(assemble_features(ctx, flags), columns=feature_columns(flags),
                     index=d.index)
    y_ix = ball_outcome_labels(d).map(OUTCOME_IX).to_numpy()
    meta = d[["match_id", "season", "innings_index", "over", "phase"]].copy()
    return X, y_ix, meta


# --------------------------------------------------------------------------- #
@dataclass
class BallState:
    innings: int
    over: int
    ball_in_over: int
    score: int
    wickets: int
    venue: str
    season: int
    striker_id: str
    non_striker_id: str
    bowler_id: str
    striker_balls_faced: int = 0
    striker_runs: int = 0
    target: int | None = None
    neutral_venue: bool = False
    day_night: bool = True
    extras: dict = field(default_factory=dict)
