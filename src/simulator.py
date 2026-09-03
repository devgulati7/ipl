"""Monte Carlo innings / match simulator.  [spec 6]

Turns ball-outcome predictions into match predictions. Task B (win probability)
is THIS, never a separate classifier.

Vectorised: N sims advance in lockstep, one `ball_model.predict_proba` call per
delivery over the active sims. Features are built ONLY through
`features.assemble_features` (single source of truth).

MVP mechanics implemented:
    strike rotation (odd runs, end of over), wicket -> next batter, 10-wickets
    all-out, 20-over cap, target reached ends the chase, wides/no-balls add a run
    and are re-bowled (don't consume a legal ball), empirical-free bowler policy
    (state-independent round-robin respecting the 4-over quota and the
    no-consecutive-overs rule).
MVP simplifications (loop / later phases): no free-hit effect, no byes/leg-byes
channel, no Impact Player, DLS flag-only, and ties are resolved by a fair coin
rather than a simulated Super Over. All flagged in FINDINGS later.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import assemble_features, phase_of_over

STATUS = "implemented"

# class index -> (runs off bat added to score, is_legal_ball, is_wicket)
_OUTCOME = {
    0: (0, True, False), 1: (1, True, False), 2: (2, True, False),
    3: (3, True, False), 4: (4, True, False), 5: (6, True, False),
    6: (0, True, True),                        # wicket
    7: (1, False, False),                      # wide
    8: (1, False, False),                      # no-ball
}
_RUNS = np.array([0, 1, 2, 3, 4, 6, 0, 1, 1])
_LEGAL = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0])
_WICKET = np.array([0, 0, 0, 0, 0, 0, 1, 0, 0])


@dataclass
class SimConfig:
    n_sims: int = 10_000
    bowler_policy: str = "empirical"
    super_over: bool = True
    impact_player: bool = True
    dls: str = "flag_only"


@dataclass
class TeamSetup:
    batting_order: list[str]          # >= 2 player ids, in order
    bowlers: list[str]                # bowler ids available


@dataclass
class MatchSetup:
    season: int
    is_neutral_venue: bool
    first: TeamSetup                  # team batting first
    second: TeamSetup                 # team batting second
    a_bats_first: bool               # for reporting P(team_a wins)


@dataclass
class SimResult:
    p_team_a_wins: float
    ci: tuple
    innings1_scores: np.ndarray
    innings2_scores: np.ndarray
    n_sims: int
    extras: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
def bowler_schedule(bowlers: list[str], n_overs: int = 20) -> list[str]:
    """State-independent MVP policy: cycle bowlers, never the same bowler two
    overs running, never more than 4 overs each."""
    used = {b: 0 for b in bowlers}
    sched: list[str] = []
    i = 0
    for _ in range(n_overs):
        pick = None
        for step in range(len(bowlers)):
            cand = bowlers[(i + step) % len(bowlers)]
            if used[cand] < 4 and (not sched or sched[-1] != cand):
                pick = cand
                i = (i + step + 1) % len(bowlers)
                break
        if pick is None:                          # quotas exhausted -> reuse
            pick = min((b for b in bowlers if not sched or sched[-1] != b),
                       key=lambda b: used[b], default=bowlers[0])
        used[pick] += 1
        sched.append(pick)
    return sched


class BowlerPolicy:
    """Learned bowler-selection policy (spec 6, idea #11).

    From training history, each bowler gets a 20-long over-usage profile
    P(over | that bowler bowls). At sim time we lay out 20 overs greedily,
    each over going to the quota-eligible, non-consecutive bowler whose profile
    most favours that over number. Leak-free: fit on TRAIN deliveries only.
    """

    def __init__(self, profile: dict[str, np.ndarray]):
        self.profile = profile

    @classmethod
    def learn(cls, deliveries) -> "BowlerPolicy":
        d = deliveries[deliveries["innings_index"] < 2]
        prof: dict[str, np.ndarray] = {}
        g = d.groupby(["bowler", "over"]).size().unstack(fill_value=0)
        g = g.reindex(columns=range(20), fill_value=0)
        for bowler, row in g.iterrows():
            v = row.to_numpy(dtype=float)
            s = v.sum()
            prof[bowler] = v / s if s > 0 else np.full(20, 1 / 20)
        return cls(prof)

    def schedule(self, bowlers: list[str], n_overs: int = 20) -> list[str]:
        if not self.profile:
            return bowler_schedule(bowlers, n_overs)
        prof = {b: self.profile.get(b, np.full(20, 1 / 20)) for b in bowlers}
        used = {b: 0 for b in bowlers}
        sched: list[str] = []
        for over in range(n_overs):
            cands = [b for b in bowlers
                     if used[b] < 4 and (not sched or sched[-1] != b)]
            if not cands:
                cands = [b for b in bowlers if not sched or sched[-1] != b] or bowlers
            pick = max(cands, key=lambda b: prof[b][over])
            used[pick] += 1
            sched.append(pick)
        return sched


def _rating_arrays(engine, season: int):
    """player id -> dict{phase: (sr, wkt)} for batting, {phase:(econ,wkt)} bowling.
    Missing players fall back to the phase league mean. Cached per season."""
    season = int(season)
    cache = getattr(engine, "_sim_arrays_cache", None)
    if cache is None:
        cache = engine._sim_arrays_cache = {}
    if season in cache:
        return cache[season]
    tbl = engine.table_as_of(season)
    bat, bowl = {}, {}
    for ph in ("powerplay", "middle", "death"):
        sub = tbl[tbl["phase"] == ph].set_index("player")
        bat[ph] = sub[["batter_sr", "batter_wkt"]].to_dict("index")
        bowl[ph] = sub[["bowler_econ", "bowler_wkt"]].to_dict("index")
    league = {ph: engine.league_row(ph, season) for ph in ("powerplay", "middle", "death")}
    cache[season] = (bat, bowl, league)
    return bat, bowl, league


def _lookup(ids, phase, table, league, keys):
    lm = league[phase]
    a = np.empty(len(ids)); b = np.empty(len(ids))
    d = table[phase]
    for i, pid in enumerate(ids):
        row = d.get(pid)
        if row is None:
            a[i], b[i] = lm[keys[0]], lm[keys[1]]
        else:
            a[i], b[i] = row[keys[0]], row[keys[1]]
    return a, b


def simulate_innings(order, schedule, target, setup, ball_model, bat_tbl,
                     bowl_tbl, league, rng, n_sims, flags=None):
    flags = flags or {}
    order = list(order)
    n_bat = len(order)
    score = np.zeros(n_sims)
    wkts = np.zeros(n_sims, dtype=int)
    done = np.zeros(n_sims, dtype=bool)
    striker = np.zeros(n_sims, dtype=int)
    nonstriker = np.ones(n_sims, dtype=int)
    next_bat = np.full(n_sims, 2, dtype=int)
    chasing = target is not None
    tgt = (np.broadcast_to(np.asarray(target, dtype=float), (n_sims,)).copy()
           if chasing else np.zeros(n_sims))

    # optional per-sim state (mirrors features.build_table's within-innings state)
    faced = np.zeros((n_sims, n_bat + 12), dtype=int)   # balls faced per batter slot
    bowled = {}                                          # bowler id -> balls this innings
    part_runs = np.zeros(n_sims); part_balls = np.zeros(n_sims, dtype=int)
    venue_rpb = float(getattr(setup, "venue_rpb", np.nan))

    bat_sr = {ph: _lookup(order, ph, bat_tbl, league, ("batter_sr", "batter_wkt"))[0]
              for ph in ("powerplay", "middle", "death")}
    bat_wk = {ph: _lookup(order, ph, bat_tbl, league, ("batter_sr", "batter_wkt"))[1]
              for ph in ("powerplay", "middle", "death")}

    for over in range(20):
        if done.all():
            break
        ph = phase_of_over(over)
        bwl = schedule[over]
        be = bowl_tbl[ph].get(bwl, {"bowler_econ": league[ph]["bowler_econ"],
                                    "bowler_wkt": league[ph]["bowler_wkt"]})
        b_econ, b_wkt = be["bowler_econ"], be["bowler_wkt"]
        bowled.setdefault(bwl, np.zeros(n_sims, dtype=int))
        legal = np.zeros(n_sims, dtype=int)

        for _ in range(15):
            active = (~done) & (legal < 6)
            idx = np.nonzero(active)[0]
            if idx.size == 0:
                break
            s_idx = np.clip(striker[idx], 0, faced.shape[1] - 1)
            ctx = {
                "innings_no": (2 if chasing else 1),
                "over": over,
                "ball_in_over": legal[idx] + 1,
                "balls_bowled": over * 6 + legal[idx],
                "wickets_fallen": wkts[idx],
                "current_score": score[idx],
                "is_neutral_venue": float(setup.is_neutral_venue),
                "target": tgt[idx],
                "batter_sr": bat_sr[ph][np.clip(striker[idx], 0, n_bat - 1)],
                "batter_wkt": bat_wk[ph][np.clip(striker[idx], 0, n_bat - 1)],
                "bowler_econ": b_econ,
                "bowler_wkt": b_wkt,
            }
            if flags.get("batter_settling"):
                ctx["batter_balls_faced"] = faced[idx, s_idx]
            if flags.get("bowler_workload"):
                ctx["bowler_balls_bowled"] = bowled[bwl][idx]
            if flags.get("partnership"):
                ctx["partnership_runs"] = part_runs[idx]
                ctx["partnership_balls"] = part_balls[idx]
            if flags.get("venue_par"):
                ctx["venue_rpb"] = venue_rpb

            probs = ball_model.predict_proba_fast(assemble_features(ctx, flags))
            u = rng.random((idx.size, 1))
            draw = (u < np.cumsum(probs, axis=1)).argmax(axis=1)

            runs = _RUNS[draw]
            is_legal = _LEGAL[draw].astype(bool)
            is_wkt = _WICKET[draw].astype(bool)
            leg_idx = idx[is_legal]

            score[idx] += runs
            legal[leg_idx] += 1
            faced[leg_idx, np.clip(striker[leg_idx], 0, faced.shape[1] - 1)] += 1
            bowled[bwl][leg_idx] += 1
            part_runs[idx] += runs
            part_balls[leg_idx] += 1

            w = idx[is_wkt]
            wkts[w] += 1
            allout = wkts[w] >= 10
            done[w[allout]] = True
            cont = w[~allout]
            striker[cont] = next_bat[cont]
            next_bat[cont] += 1
            part_runs[w] = 0.0
            part_balls[w] = 0

            odd = leg_idx[(runs[is_legal] % 2 == 1)]
            striker[odd], nonstriker[odd] = nonstriker[odd], striker[odd]

            if chasing:
                done[idx[score[idx] >= tgt[idx]]] = True

        alive = ~done
        striker[alive], nonstriker[alive] = nonstriker[alive].copy(), striker[alive].copy()

    return score


def simulate_match(setup: MatchSetup, ball_model, ratings, cfg: SimConfig,
                   seed: int, flags: dict | None = None,
                   policy: "BowlerPolicy | None" = None) -> SimResult:
    from .config import rng_from

    rng = rng_from(seed, "simulator", setup.season, cfg.n_sims)
    bat_tbl, bowl_tbl, league = _rating_arrays(ratings, setup.season)

    if policy is not None and cfg.bowler_policy == "empirical":
        sched1 = policy.schedule(setup.second.bowlers)
        sched2 = policy.schedule(setup.first.bowlers)
    else:
        sched1 = bowler_schedule(setup.second.bowlers)   # 2nd team bowls in innings 1
        sched2 = bowler_schedule(setup.first.bowlers)

    s1 = simulate_innings(setup.first.batting_order, sched1, None, setup,
                          ball_model, bat_tbl, bowl_tbl, league, rng, cfg.n_sims, flags)
    s2 = simulate_innings(setup.second.batting_order, sched2, s1 + 1, setup,
                          ball_model, bat_tbl, bowl_tbl, league, rng, cfg.n_sims, flags)

    first_wins = s1 > s2
    tie = s1 == s2
    first_wins = first_wins | (tie & (rng.random(cfg.n_sims) < 0.5))   # MVP super over
    a_wins = first_wins if setup.a_bats_first else ~first_wins
    p = float(a_wins.mean())
    # simulation CI (binomial se over n_sims)
    se = float(np.sqrt(p * (1 - p) / cfg.n_sims))
    return SimResult(p, (max(0.0, p - 1.96 * se), min(1.0, p + 1.96 * se)),
                     s1, s2, cfg.n_sims,
                     extras={"innings1_median": float(np.median(s1)),
                             "tie_rate": float(tie.mean())})
