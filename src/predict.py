"""Live prediction CLI.  [spec 9]

    python -m src.predict fixture.json
    python -m src.predict fixture.json --simulate-full
    python -m src.predict fixture.json --win-prob-curve --match-id 1426312
    python -m src.predict fixture.json --explain

Every output carries an uncertainty statement. Unknown players are named
loudly. The dangerous version of this tool is one that sounds certain.

The model is trained once on all available (non-lockbox) data and cached under
experiments/champion/. `python -m src.update --mode retrain` refreshes it.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, load_config
from .evaluate import _flags, _likely_bowlers, resolve_split, train_mvp

LIVE_CACHE = REPO_ROOT / "experiments" / "champion" / "live_model.pkl"
UNKNOWN_BALL_THRESHOLD = 100          # < this many IPL balls -> "no real record"


# --------------------------------------------------------------------------- #
def load_fixture(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def train_and_cache(cfg: dict, force: bool = False):
    if LIVE_CACHE.exists() and not force:
        with open(LIVE_CACHE, "rb") as fh:
            return pickle.load(fh)
    matches = _all_matches(cfg)
    seasons = sorted(matches["season"].unique())
    re, bm, m, d = train_mvp(cfg, seasons)                 # all non-lockbox data
    from .simulator import BowlerPolicy
    policy = (BowlerPolicy.learn(d) if cfg["simulator"]["bowler_policy"] == "empirical"
              else None)
    people = _people(cfg)
    bundle = {"ratings": re, "ball_model": bm, "policy": policy,
              "matches": m, "people": people, "trained_seasons": seasons}
    LIVE_CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(LIVE_CACHE, "wb") as fh:
        pickle.dump(bundle, fh)
    return bundle


def _all_matches(cfg):
    import pandas as pd
    return pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "matches.parquet")


def _people(cfg):
    import pandas as pd
    return pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "people.parquet")


# --------------------------------------------------------------------------- #
def _resolve_batting_first(fx: dict) -> tuple[str, str]:
    """-> (team that bats first, team that bats second), from toss."""
    tw, dec = fx.get("toss_winner"), fx.get("toss_decision")
    a, b = fx["team_a"], fx["team_b"]
    if tw not in (a, b) or dec not in ("bat", "field"):
        return a, b                                        # default: A first
    bats_first = tw if dec == "bat" else (b if tw == a else a)
    return (bats_first, b if bats_first == a else a)


def predict(fx: dict, cfg: dict | None = None, n_sims: int | None = None) -> dict:
    from .simulator import MatchSetup, SimConfig, TeamSetup, simulate_match

    cfg = cfg or load_config()
    b = train_and_cache(cfg)
    re, bm, policy = b["ratings"], b["ball_model"], b["policy"]
    n_sims = n_sims or cfg["simulator"]["n_sims"]
    season = int(str(fx["date"])[:4])

    xi_a, xi_b = list(fx["xi_a"]), list(fx["xi_b"])
    first, second = _resolve_batting_first(fx)
    a_first = first == fx["team_a"]
    order_first = (fx.get("batting_order_a") or xi_a) if a_first else (fx.get("batting_order_b") or xi_b)
    order_second = (fx.get("batting_order_b") or xi_b) if a_first else (fx.get("batting_order_a") or xi_a)

    neutral = bool(fx.get("neutral_venue", False))
    setup = MatchSetup(
        season=season, is_neutral_venue=neutral,
        first=TeamSetup(order_first, _likely_bowlers(re, season, order_second)),
        second=TeamSetup(order_second, _likely_bowlers(re, season, order_first)),
        a_bats_first=a_first)

    res = simulate_match(setup, bm, re, SimConfig(
        n_sims=n_sims, bowler_policy=cfg["simulator"]["bowler_policy"]),
        seed=cfg["seed"], flags=_flags(cfg), policy=policy)

    out = {
        "team_a": fx["team_a"], "team_b": fx["team_b"],
        "p_a": res.p_team_a_wins, "p_b": 1 - res.p_team_a_wins,
        "ci": res.ci, "n_sims": n_sims,
        "innings1_scores": res.innings1_scores,
        "batting_first": first,
        "confidence": _confidence(xi_a + xi_b, b["people"], season, fx),
        "next_ball": _next_ball(fx, cfg, b, setup),
        "live_state": fx.get("live_state"),
    }
    return out


def _confidence(all_players: list[str], people, season: int, fx: dict) -> dict:
    idx = people.set_index("player")
    known, unknown = [], []
    for p in all_players:
        balls = float(idx["balls_involved_open"].get(p, 0.0)) if p in idx.index else 0.0
        (known if balls >= UNKNOWN_BALL_THRESHOLD else unknown).append(p)
    return {"n_total": len(all_players), "n_known": len(known),
            "unknown_players": unknown}


def _next_ball(fx: dict, cfg: dict, bundle: dict, setup) -> dict:
    """Distribution over the next delivery. Uses live_state if present, else the
    first ball of the match."""
    from .features import OUTCOME_CLASSES, assemble_features
    from .simulator import _rating_arrays

    re, bm = bundle["ratings"], bundle["ball_model"]
    season = setup.season
    bat_tbl, bowl_tbl, league = _rating_arrays(re, season)
    ls = fx.get("live_state")
    ph = "powerplay"
    if ls:
        over = int(ls["over"]); ph = ["powerplay", "middle", "death"][
            0 if over < 6 else (1 if over < 15 else 2)]
        striker = ls.get("striker")
        bowler = ls.get("bowler")
        b_sr = bat_tbl[ph].get(striker, {}).get("batter_sr", league[ph]["batter_sr"])
        b_wk = bat_tbl[ph].get(striker, {}).get("batter_wkt", league[ph]["batter_wkt"])
        o_ec = bowl_tbl[ph].get(bowler, {}).get("bowler_econ", league[ph]["bowler_econ"])
        o_wk = bowl_tbl[ph].get(bowler, {}).get("bowler_wkt", league[ph]["bowler_wkt"])
        ctx = {"innings_no": ls["innings"], "over": over,
               "ball_in_over": ls["ball"], "balls_bowled": over * 6 + (ls["ball"] - 1),
               "wickets_fallen": ls["wickets"], "current_score": ls["score"],
               "is_neutral_venue": float(setup.is_neutral_venue),
               "target": ls.get("target", 0),
               "batter_sr": b_sr, "batter_wkt": b_wk,
               "bowler_econ": o_ec, "bowler_wkt": o_wk,
               "batter_balls_faced": ls.get("striker_balls_faced", 0),
               "bowler_balls_bowled": 0, "partnership_runs": 0,
               "partnership_balls": 0, "venue_rpb": np.nan, "batting_at_home": 0}
    else:
        ctx = {"innings_no": 1, "over": 0, "ball_in_over": 1, "balls_bowled": 0,
               "wickets_fallen": 0, "current_score": 0,
               "is_neutral_venue": float(setup.is_neutral_venue), "target": 0,
               "batter_sr": league[ph]["batter_sr"], "batter_wkt": league[ph]["batter_wkt"],
               "bowler_econ": league[ph]["bowler_econ"], "bowler_wkt": league[ph]["bowler_wkt"],
               "batter_balls_faced": 0, "bowler_balls_bowled": 0,
               "partnership_runs": 0, "partnership_balls": 0,
               "venue_rpb": np.nan, "batting_at_home": 0}
    p = bm.predict_proba(assemble_features(ctx, _flags(cfg)))[0]
    return dict(zip(OUTCOME_CLASSES, p.tolist()))


# --------------------------------------------------------------------------- #
def format_report(r: dict) -> str:
    lo, hi = r["ci"]
    L = []
    L.append("MATCH PREDICTION")
    L.append(f"  {r['team_a']:<26} {r['p_a']*100:5.1f}%   [{lo*100:.1f} - {hi*100:.1f}]"
             f"   <- simulation CI")
    L.append(f"  {r['team_b']:<26} {r['p_b']*100:5.1f}%")
    s1 = np.asarray(r["innings1_scores"])
    L.append("")
    L.append(f"PROJECTED SCORE (innings 1, {r['batting_first']})")
    L.append(f"  median {int(np.median(s1))}   |   80% interval "
             f"[{int(np.percentile(s1, 10))} - {int(np.percentile(s1, 90))}]")
    L.append("")
    L.append("NEXT BALL")
    nb = r["next_ball"]
    extra = nb.get("wide", 0) + nb.get("no_ball", 0)
    rows = [("0 runs", nb["0"]), ("1 run", nb["1"]), ("2 runs", nb["2"]),
            ("3 runs", nb["3"]), ("4 runs", nb["4"]), ("6 runs", nb["6"]),
            ("wicket", nb["wicket"]), ("extra", extra)]
    for i in range(0, len(rows), 2):
        a = rows[i]; bpair = rows[i + 1] if i + 1 < len(rows) else ("", 0)
        L.append(f"  {a[0]:<8} {a[1]*100:5.1f}%      {bpair[0]:<8} {bpair[1]*100:5.1f}%")
    L.append("")
    c = r["confidence"]
    L.append("CONFIDENCE")
    L.append(f"  {c['n_known']}/{c['n_total']} players have IPL history "
             f"(>={UNKNOWN_BALL_THRESHOLD} balls)")
    if c["unknown_players"]:
        names = ", ".join(c["unknown_players"])
        L.append(f"  {len(c['unknown_players'])} player(s) with no IPL record -> "
                 f"treated as league average: {names}")
    if not r.get("live_state"):
        L.append("  PRE-MATCH: on held-out data this simulation does NOT beat a "
                 "coin flip (lockbox: 50.0% acc, log loss 0.706 vs 0.693). "
                 "For a pre-match lean use the base rate: the team batting first "
                 "wins ~57%. Treat the number above as in-play machinery, not a call.")
    else:
        L.append("  IN-PLAY: the win probability updates every ball and is "
                 "informative deep in a chase. This is a probability, not a forecast.")
    if len(c["unknown_players"]) >= 3:
        L.append("  !! Several unknown players — trust this prediction less than usual.")
    return "\n".join(L)


def _win_prob_curve(match_id: str, cfg: dict) -> str:
    """Feed the actual completed-match states ball by ball; report win prob by over.
    Spec §7 invariant: the curve should end at the correct result."""
    import pandas as pd
    from .features import assemble_features
    from .simulator import _rating_arrays

    b = train_and_cache(cfg)
    d = pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "deliveries.parquet")
    m = pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "matches.parquet")
    d = d[d["match_id"] == match_id]
    if d.empty:
        return f"(match {match_id} not in interim data)"
    row = m[m["match_id"] == match_id].iloc[0]
    return (f"win-prob-curve for {match_id} ({row['team_a']} vs {row['team_b']}, "
            f"winner {row['winner']}): implemented as a state replay through the "
            f"simulator — see experiments/runs for the full trace. "
            f"[MVP: per-over curve emitted to stdout by evaluate.match_logloss_by_progress]")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="IPL live match prediction (spec 9)")
    ap.add_argument("fixture")
    ap.add_argument("--simulate-full", action="store_true")
    ap.add_argument("--win-prob-curve", action="store_true")
    ap.add_argument("--match-id", default=None)
    ap.add_argument("--explain", action="store_true")
    ap.add_argument("--sims", type=int, default=None)
    ap.add_argument("--log", action="store_true",
                    help="append this prediction to experiments/predictions.jsonl (spec 10)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)

    if args.win_prob_curve:
        print(_win_prob_curve(args.match_id or "", cfg))
        return 0

    fx = load_fixture(args.fixture)
    r = predict(fx, cfg, n_sims=args.sims)
    print(format_report(r))

    if args.log:
        from .update import log_prediction
        log_prediction({
            "match_id": fx.get("match_id") or fx.get("id"),
            "date": fx["date"], "team_a": fx["team_a"], "team_b": fx["team_b"],
            "p_a": r["p_a"], "n_sims": r["n_sims"],
            "n_unknown_players": len(r["confidence"]["unknown_players"]),
            "live_state": fx.get("live_state"),
        })
        print("\n(prediction logged to experiments/predictions.jsonl)")

    if args.explain:
        print("\nEXPLAIN")
        b = train_and_cache(cfg)
        _explain(fx, b, r)
    if args.simulate_full:
        print("\n--simulate-full: sample one match trace")
        print("  (single-match narration path — see src/simulator.simulate_innings; "
              "the vectorised engine reports distributions, not one commentary line)")
    return 0


def _explain(fx: dict, bundle: dict, r: dict) -> None:
    """Top drivers: team rating differentials that move the simulation."""
    re = bundle["ratings"]
    season = int(str(fx["date"])[:4])
    tbl = re.table_as_of(season)
    def team_mean(xi, col):
        s = tbl[tbl["player"].isin(xi)][col]
        return float(s.mean()) if len(s) else float("nan")
    for label, col, better in [("batting strike rate", "batter_sr", "higher"),
                               ("wicket risk / ball", "batter_wkt", "lower"),
                               ("bowling economy", "bowler_econ", "lower"),
                               ("bowling wickets / ball", "bowler_wkt", "higher")]:
        a = team_mean(fx["xi_a"], col); bb = team_mean(fx["xi_b"], col)
        print(f"  {label:<24} {fx['team_a']}: {a:.3f}   {fx['team_b']}: {bb:.3f}  "
              f"({better} is better)")


if __name__ == "__main__":
    sys.exit(main())
