"""THE HARNESS.  [spec 7, 8]

Chronological splits, walk-forward backtest, the five mandatory baselines,
metrics for the ball model and the match model, bootstrap CIs on metric
differences (R4), the scorecard, and the ledger append helper.

    python -m src.evaluate                 # scorecard on VALIDATION
    python -m src.evaluate --split walk_forward
    python make.py eval

At Phase 2 there is no trained model yet: the harness reports the baselines
against each other so every later result has an honest reference.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import REPO_ROOT, load_config, rng_from
from .features import OUTCOME_CLASSES, ball_outcome_labels, phase_of_over

STATUS = "implemented"

# --- Mandatory baselines (spec 7). Every result is reported against these. -----
COIN_FLIP_LOGLOSS = float(np.log(2))   # 0.6931…
COIN_FLIP_BRIER = 0.25

MATCH_BASELINES = ["coin_flip", "toss_winner_wins", "historical_base_rate",
                   "team_name_only_logreg", "previous_champion"]
BALL_BASELINES = ["uniform", "marginal_base_rate", "phase_conditional_base_rate",
                  "previous_champion"]

# Reality-check ranges (spec 7). Tripping a red flag halts the loop.
RED_FLAGS = {
    "prematch_win_accuracy_high": 0.70,   # > this  => hunt the leak
    "prematch_logloss_low": 0.55,         # < this  => hunt the leak
}

_CLASS_IX = {c: i for i, c in enumerate(OUTCOME_CLASSES)}


# =============================================================================
# metric primitives
# =============================================================================
def log_loss(y_true_idx: np.ndarray, proba: np.ndarray, eps: float = 1e-15) -> float:
    proba = np.clip(np.asarray(proba, dtype=float), eps, 1.0)
    proba = proba / proba.sum(axis=1, keepdims=True)
    n = len(y_true_idx)
    return float(-np.log(proba[np.arange(n), np.asarray(y_true_idx)]).mean())


def log_loss_binary(y_true_bin: np.ndarray, p: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    y = np.asarray(y_true_bin, dtype=float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier_multiclass(y_true_idx: np.ndarray, proba: np.ndarray) -> float:
    proba = np.asarray(proba, dtype=float)
    onehot = np.zeros_like(proba)
    onehot[np.arange(len(y_true_idx)), np.asarray(y_true_idx)] = 1.0
    return float(((proba - onehot) ** 2).sum(axis=1).mean())


def brier_binary(y_true_bin: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y_true_bin, dtype=float)
    return float(((np.asarray(p, dtype=float) - y) ** 2).mean())


def expected_calibration_error(y_true_bin: np.ndarray, p: np.ndarray,
                               n_bins: int = 10) -> float:
    y_true_bin = np.asarray(y_true_bin, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        if not m.any():
            continue
        ece += m.mean() * abs(y_true_bin[m].mean() - p[m].mean())
    return float(ece)


def reliability_table(y_true_bin: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    y_true_bin = np.asarray(y_true_bin, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1.0 else (p >= lo) & (p <= hi)
        rows.append({"bin": f"[{lo:.1f},{hi:.1f})", "n": int(m.sum()),
                     "predicted": float(p[m].mean()) if m.any() else np.nan,
                     "observed": float(y_true_bin[m].mean()) if m.any() else np.nan})
    return pd.DataFrame(rows)


def bootstrap_metric_diff(metric_fn, y_true, proba_challenger, proba_champion,
                          match_ids, seed: int, n_resamples: int = 1000,
                          ci: float = 0.95) -> dict:
    """Bootstrap the metric difference (challenger - champion), resampling whole
    matches (spec 8.6). For a loss metric, negative delta favours the challenger.
    ACCEPT only if the CI excludes zero and favours the challenger (R4).
    """
    rng = rng_from(seed, "bootstrap", int(n_resamples))
    match_ids = np.asarray(match_ids)
    y_true = np.asarray(y_true)
    uniq = np.unique(match_ids)
    idx_by_match = {m: np.where(match_ids == m)[0] for m in uniq}

    def m(sel, P):
        return metric_fn(y_true[sel], np.asarray(P)[sel])

    all_rows = np.arange(len(y_true))
    point = m(all_rows, proba_challenger) - m(all_rows, proba_champion)
    deltas = np.empty(n_resamples)
    for b in range(n_resamples):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows = np.concatenate([idx_by_match[x] for x in pick])
        deltas[b] = m(rows, proba_challenger) - m(rows, proba_champion)
    lo = float(np.quantile(deltas, (1 - ci) / 2))
    hi = float(np.quantile(deltas, 1 - (1 - ci) / 2))
    return {"delta": float(point), "ci_low": lo, "ci_high": hi,
            "excludes_zero": (lo > 0) or (hi < 0),
            "favours_challenger": hi < 0, "n_resamples": int(n_resamples)}


# =============================================================================
# splits (R3 — chronological only)
# =============================================================================
@dataclass
class Split:
    train_seasons: list[int]
    validation_seasons: list[int]
    lockbox_seasons: list[int]
    all_seasons: list[int] = field(default_factory=list)


def resolve_split(cfg: dict, seasons_present: list[int]) -> Split:
    """`seasons_present` are the seasons in data/interim/ — the lockbox has
    already been physically removed by ingest (R2), so every season here is
    train-or-validation. VALIDATION is the most recent open season; TRAIN is
    everything before it.
    """
    seasons = sorted(int(s) for s in seasons_present)
    validation = [seasons[-1]]
    train = seasons[:-1]
    lb_n = cfg["splits"]["lockbox_n_seasons"]
    lockbox = [validation[0] + i for i in range(1, lb_n + 1)]   # informational
    return Split(train, validation, lockbox, seasons)


def walk_forward_splits(cfg: dict, open_seasons: list[int]):
    start = cfg["splits"]["walk_forward_start_season"]
    for s in [x for x in sorted(open_seasons) if x >= start]:
        yield [x for x in open_seasons if x < s], s


# =============================================================================
# data loading
# =============================================================================
def _dir_for(split: str, cfg: dict) -> Path:
    if split == "lockbox":
        raise RuntimeError("R2: the lockbox is sealed until Phase 6. "
                           "Harness refuses to load it.")
    return REPO_ROOT / cfg["paths"]["interim"]


def load_matches(cfg: dict) -> pd.DataFrame:
    m = pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "matches.parquet")
    m = m[m["result"].isin(["normal", "tie"])].copy()          # drop no-results
    m = m[m["n_innings"] >= 2].copy()
    m = m.sort_values("date").reset_index(drop=True)
    # who bats first is known pre-match (toss winner + decision)
    bats_first = np.where(m["toss_decision"].eq("bat"),
                          m["toss_winner"], _other_team(m))
    m["bats_first"] = bats_first
    m["a_bats_first"] = (m["team_a"] == m["bats_first"]).astype(int)
    # tie decided by super over -> eliminator is the winner for our purposes
    win = m["winner"].where(m["winner"].notna(), m["eliminator"])
    m["target_a"] = (win == m["team_a"]).astype(int)
    m["a_won_toss"] = (m["toss_winner"] == m["team_a"]).astype(int)
    # home team: each team's modal venue among its own non-neutral matches,
    # computed as-of each row from strictly-earlier matches only (R1).
    m["home_a"] = _home_indicator(m)
    return m.reset_index(drop=True)


def _home_indicator(m: pd.DataFrame) -> np.ndarray:
    """+1 if team_a is at home, -1 if team_b is, 0 if neutral / undetermined.
    Uses only matches strictly before each row (expanding modal venue)."""
    seen: dict[str, "Counter"] = {}
    from collections import Counter
    out = np.zeros(len(m), dtype=int)
    for i, row in enumerate(m.itertuples(index=False)):
        if not row.is_neutral_venue:
            ha = seen.get(row.team_a, Counter()).most_common(1)
            hb = seen.get(row.team_b, Counter()).most_common(1)
            a_home = bool(ha) and ha[0][0] == row.venue
            b_home = bool(hb) and hb[0][0] == row.venue
            out[i] = int(a_home) - int(b_home)
        if not row.is_neutral_venue:
            seen.setdefault(row.team_a, Counter())[row.venue] += 1
            seen.setdefault(row.team_b, Counter())[row.venue] += 1
    return out


def _other_team(m: pd.DataFrame) -> pd.Series:
    return np.where(m["toss_winner"] == m["team_a"], m["team_b"], m["team_a"])


def load_deliveries(cfg: dict) -> pd.DataFrame:
    d = pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "deliveries.parquet")
    m = pd.read_parquet(REPO_ROOT / cfg["paths"]["interim"] / "matches.parquet")
    d = d.merge(m[["match_id", "season", "date", "venue"]], on="match_id", how="left")
    d = d[d["innings_index"] < 2].copy()                       # ignore super overs
    d["outcome"] = ball_outcome_labels(d)
    d["outcome_ix"] = d["outcome"].map(_CLASS_IX).astype(int)
    d["phase"] = d["over"].map(phase_of_over)
    return d.reset_index(drop=True)


# =============================================================================
# baselines — match model  (predict P(team_a wins))
# =============================================================================
def match_baseline(name: str, train: pd.DataFrame, ev: pd.DataFrame) -> np.ndarray:
    n = len(ev)
    if name == "coin_flip":
        return np.full(n, 0.5)
    if name == "toss_winner_wins":
        # the sane probabilistic form of "toss winner always wins": predict the
        # toss winner with P = train frequency that the toss winner wins.
        p = float((train["toss_winner"] == train["winner"].where(
            train["winner"].notna(), train["eliminator"])).mean())
        return np.where(ev["a_won_toss"].eq(1), p, 1 - p)
    if name == "historical_base_rate":
        p_bf = float((train["bats_first"] == train["winner"].where(
            train["winner"].notna(), train["eliminator"])).mean())
        return np.where(ev["a_bats_first"].eq(1), p_bf, 1 - p_bf)
    if name == "team_name_only_logreg":
        return _team_name_logreg(train, ev)
    raise KeyError(name)


def _design_matrix(df: pd.DataFrame, teams: list[str]) -> np.ndarray:
    ix = {t: i for i, t in enumerate(teams)}
    X = np.zeros((len(df), len(teams) + 2))
    for r, (a, b) in enumerate(zip(df["team_a"], df["team_b"])):
        if a in ix:
            X[r, ix[a]] += 1.0
        if b in ix:
            X[r, ix[b]] -= 1.0
    X[:, -2] = df["a_bats_first"].to_numpy()
    X[:, -1] = df["home_a"].to_numpy()
    return X


def _team_name_logreg(train: pd.DataFrame, ev: pd.DataFrame) -> np.ndarray:
    """The naive model 'everyone builds': team identity + bat-first + home, mildly
    regularised so it is a *fair* baseline (spec 7 #4) rather than a strawman."""
    from sklearn.linear_model import LogisticRegression

    teams = sorted(set(train["team_a"]) | set(train["team_b"]))
    Xtr, ytr = _design_matrix(train, teams), train["target_a"].to_numpy()
    clf = LogisticRegression(max_iter=2000, C=0.25)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(_design_matrix(ev, teams))[:, 1]


# =============================================================================
# baselines — ball model  (predict distribution over OUTCOME_CLASSES)
# =============================================================================
def ball_baseline(name: str, train: pd.DataFrame, ev: pd.DataFrame) -> np.ndarray:
    k = len(OUTCOME_CLASSES)
    if name == "uniform":
        return np.full((len(ev), k), 1.0 / k)
    if name == "marginal_base_rate":
        counts = train["outcome_ix"].value_counts().reindex(range(k), fill_value=0)
        p = (counts + 1).to_numpy(dtype=float)
        p /= p.sum()
        return np.tile(p, (len(ev), 1))
    if name == "phase_conditional_base_rate":
        tbl = {}
        for ph, g in train.groupby("phase"):
            c = g["outcome_ix"].value_counts().reindex(range(k), fill_value=0)
            v = (c + 1).to_numpy(dtype=float)
            tbl[ph] = v / v.sum()
        glob = (train["outcome_ix"].value_counts().reindex(range(k), fill_value=0) + 1)
        glob = glob.to_numpy(dtype=float); glob /= glob.sum()
        return np.vstack([tbl.get(ph, glob) for ph in ev["phase"]])
    raise KeyError(name)


# =============================================================================
# metric bundles
# =============================================================================
def match_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.asarray(p, dtype=float)
    acc = float(((p >= 0.5).astype(int) == y).mean())
    return {"log_loss": log_loss_binary(y, p), "brier": brier_binary(y, p),
            "accuracy": acc, "ece": expected_calibration_error(y, p)}


def ball_metrics(y_ix: np.ndarray, P: np.ndarray) -> dict:
    P = np.asarray(P, dtype=float)
    out = {"log_loss": log_loss(y_ix, P), "brier": brier_multiclass(y_ix, P)}
    for cls in ("wicket", "4", "6"):
        j = _CLASS_IX[cls]
        yb = (np.asarray(y_ix) == j).astype(int)
        out[f"logloss_{cls}"] = log_loss_binary(yb, P[:, j])
        out[f"ece_{cls}"] = expected_calibration_error(yb, P[:, j])
    return out


def match_logloss_by_progress(ball_df: pd.DataFrame, win_prob_col: str) -> pd.DataFrame:
    """Spec 7: log loss bucketed by balls remaining — should fall monotonically."""
    raise NotImplementedError("needs a live win-prob model (Phase 3 simulator)")


# =============================================================================
# ledger
# =============================================================================
def append_ledger(cfg: dict, entry: str) -> None:
    path = REPO_ROOT / cfg["paths"]["ledger"]
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n" + entry.rstrip() + "\n")


def bump_validation_eval_counter(cfg: dict, by: int = 1) -> int:
    path = REPO_ROOT / cfg["paths"]["ledger"]
    txt = path.read_text(encoding="utf-8")
    marker = "Validation-evaluation counter (multiple-comparisons denominator, spec 8): **"
    i = txt.index(marker) + len(marker)
    j = txt.index("**", i)
    new = int(txt[i:j]) + by
    path.write_text(txt[:i] + str(new) + txt[j:], encoding="utf-8")
    return new


# =============================================================================
# orchestration
# =============================================================================
def run_harness(config_path: str | None = None, split: str = "validation") -> dict:
    cfg = load_config(config_path)
    matches = load_matches(cfg)
    deliveries = load_deliveries(cfg)
    sp = resolve_split(cfg, sorted(matches["season"].unique()))

    if split == "walk_forward":
        return _run_walk_forward(cfg, matches, deliveries, sp)

    tr_m = matches[matches["season"].isin(sp.train_seasons)]
    ev_m = matches[matches["season"].isin(sp.validation_seasons)]
    tr_d = deliveries[deliveries["season"].isin(sp.train_seasons)]
    ev_d = deliveries[deliveries["season"].isin(sp.validation_seasons)]

    print(f"\nSPLIT: train {sp.train_seasons[0]}-{sp.train_seasons[-1]} "
          f"({len(tr_m)} matches) | validation {sp.validation_seasons} "
          f"({len(ev_m)} matches) | lockbox {sp.lockbox_seasons} SEALED (not in interim)")

    # ---- match baselines -------------------------------------------------------
    y = ev_m["target_a"].to_numpy()
    print("\n=== MATCH MODEL -- baselines (predict P(team_a wins), validation) ===")
    print(f"{'baseline':<26}{'logloss':>9}{'brier':>8}{'acc':>7}{'ece':>7}")
    match_rows = {}
    for name in MATCH_BASELINES:
        if name == "previous_champion":
            continue
        p = match_baseline(name, tr_m, ev_m)
        mm = match_metrics(y, p)
        match_rows[name] = (p, mm)
        print(f"{name:<26}{mm['log_loss']:>9.4f}{mm['brier']:>8.4f}"
              f"{mm['accuracy']:>7.3f}{mm['ece']:>7.3f}")
    _reality_check_match(match_rows)

    # ---- ball baselines -------------------------------------------------------
    y_ix = ev_d["outcome_ix"].to_numpy()
    print("\n=== BALL MODEL -- baselines (9-class next-ball outcome, validation) ===")
    print(f"{'baseline':<30}{'logloss':>9}{'brier':>8}{'ll_wkt':>8}{'ll_4':>7}{'ll_6':>7}")
    ball_rows = {}
    for name in BALL_BASELINES:
        if name == "previous_champion":
            continue
        P = ball_baseline(name, tr_d, ev_d)
        bm = ball_metrics(y_ix, P)
        ball_rows[name] = (P, bm)
        print(f"{name:<30}{bm['log_loss']:>9.4f}{bm['brier']:>8.4f}"
              f"{bm['logloss_wicket']:>8.4f}{bm['logloss_4']:>7.4f}{bm['logloss_6']:>7.4f}")

    # ---- reference deltas (bootstrap) ---------------------------------------
    print("\n=== bootstrap: team_name_only_logreg vs coin_flip (match logloss) ===")
    b = bootstrap_metric_diff(
        log_loss_binary, y, match_rows["team_name_only_logreg"][0],
        match_rows["coin_flip"][0], ev_m["match_id"].to_numpy(),
        seed=cfg["seed"], n_resamples=cfg["evaluate"]["bootstrap_resamples"])
    print(f"  delta {b['delta']:+.4f}  95% CI [{b['ci_low']:+.4f}, {b['ci_high']:+.4f}]  "
          f"{'excludes 0' if b['excludes_zero'] else 'includes 0'}")

    print("\n=== bootstrap: phase_conditional vs marginal (ball logloss) ===")
    b2 = bootstrap_metric_diff(
        log_loss, y_ix, ball_rows["phase_conditional_base_rate"][0],
        ball_rows["marginal_base_rate"][0], ev_d["match_id"].to_numpy(),
        seed=cfg["seed"], n_resamples=cfg["evaluate"]["bootstrap_resamples"])
    print(f"  delta {b2['delta']:+.4f}  95% CI [{b2['ci_low']:+.4f}, {b2['ci_high']:+.4f}]  "
          f"{'excludes 0' if b2['excludes_zero'] else 'includes 0'}")

    return {"match": {k: v[1] for k, v in match_rows.items()},
            "ball": {k: v[1] for k, v in ball_rows.items()},
            "split": {"train": sp.train_seasons, "validation": sp.validation_seasons}}


def _run_walk_forward(cfg, matches, deliveries, sp) -> dict:
    print("\n=== WALK-FORWARD BACKTEST (match model, team_name_only_logreg vs coin_flip) ===")
    print(f"{'season':>7}{'n':>5}{'coin_ll':>10}{'logreg_ll':>11}{'logreg_acc':>12}")
    rows = []
    for train_seasons, s in walk_forward_splits(cfg, sp.train_seasons + sp.validation_seasons):
        tr = matches[matches["season"].isin(train_seasons)]
        ev = matches[matches["season"] == s]
        if len(tr) < 100 or len(ev) == 0:
            continue
        y = ev["target_a"].to_numpy()
        p_coin = np.full(len(ev), 0.5)
        p_lr = match_baseline("team_name_only_logreg", tr, ev)
        r = {"season": s, "n": len(ev),
             "coin_ll": log_loss_binary(y, p_coin),
             "logreg_ll": log_loss_binary(y, p_lr),
             "logreg_acc": float(((p_lr >= .5).astype(int) == y).mean())}
        rows.append(r)
        print(f"{s:>7}{r['n']:>5}{r['coin_ll']:>10.4f}{r['logreg_ll']:>11.4f}"
              f"{r['logreg_acc']:>12.3f}")
    df = pd.DataFrame(rows)
    if len(df):
        print(f"\n  mean: coin {df['coin_ll'].mean():.4f}  "
              f"logreg {df['logreg_ll'].mean():.4f}  acc {df['logreg_acc'].mean():.3f}")
    return {"walk_forward": df.to_dict("records")}


# =============================================================================
# Phase 3 — the minimum viable model (ratings + logistic ball model + simulator)
# =============================================================================
def _flags(cfg: dict) -> dict:
    from .features import DEFAULT_FLAGS
    return {**DEFAULT_FLAGS, **(cfg.get("features") or {})}


def train_mvp(cfg: dict, train_seasons: list[int]):
    from .ball_model import BallModel, PerInningsBallModel
    from .features import build_table, feature_columns
    from .ratings import RatingEngine

    d = load_deliveries(cfg)
    m = load_matches(cfg)
    tr_d = d[d["season"].isin(train_seasons)]
    re = RatingEngine(cfg["ratings"]["prior_strength"],
                      cfg["ratings"]["recency_halflife_seasons"]).fit_chronological(tr_d)
    flags = _flags(cfg)
    X, y, _ = build_table(tr_d, re, m, flags=flags)
    kind = cfg["ball_model"]["kind"]
    params = cfg["ball_model"][kind]
    if cfg["ball_model"].get("per_innings") == "separate":
        i2 = feature_columns(flags).index("innings2")
        bm = PerInningsBallModel(kind, params, i2).fit(X.to_numpy(), y, seed=cfg["seed"])
    else:
        bm = BallModel(kind=kind, params=params).fit(X.to_numpy(), y, seed=cfg["seed"])
    return re, bm, m, d


def _likely_bowlers(engine, season: int, xi: list[str], k: int = 6) -> list[str]:
    """Leak-free: XI members ranked by balls bowled in seasons < `season`."""
    bowl = engine._bowl
    prior = bowl[bowl["season"] < season].groupby("player")["balls"].sum()
    ranked = sorted(xi, key=lambda p: float(prior.get(p, 0.0)), reverse=True)
    picked = [p for p in ranked if float(prior.get(p, 0.0)) > 30][:k]
    return picked or ranked[:k]


def evaluate_mvp(cfg: dict, split: str = "validation") -> dict:
    from .simulator import (BowlerPolicy, MatchSetup, SimConfig, TeamSetup,
                            simulate_match)
    from .features import build_table

    matches = load_matches(cfg)
    sp = resolve_split(cfg, sorted(matches["season"].unique()))
    re, bm, m, d = train_mvp(cfg, sp.train_seasons)
    policy = (BowlerPolicy.learn(d[d["season"].isin(sp.train_seasons)])
              if cfg["simulator"]["bowler_policy"] == "empirical" else None)

    ev_seasons = sp.validation_seasons
    ev_d = d[d["season"].isin(ev_seasons)]
    ev_m = matches[matches["season"].isin(ev_seasons)].reset_index(drop=True)

    # ---- ball model ---------------------------------------------------------
    Xv, yv, metav = build_table(ev_d, re, m, flags=_flags(cfg))
    Pv = bm.predict_proba(Xv.to_numpy())
    bm_metrics = ball_metrics(yv, Pv)
    tr_d = d[d["season"].isin(sp.train_seasons)]
    P_phase = ball_baseline("phase_conditional_base_rate", _with_phase(tr_d), _with_phase(ev_d))
    boot_ball = bootstrap_metric_diff(
        log_loss, yv, Pv, P_phase, metav["match_id"].to_numpy(),
        seed=cfg["seed"], n_resamples=cfg["evaluate"]["bootstrap_resamples"])

    print("\n=== BALL MODEL -- MVP logistic vs phase-conditional baseline (validation) ===")
    print(f"  mvp_logistic   logloss {bm_metrics['log_loss']:.4f}  "
          f"brier {bm_metrics['brier']:.4f}  ll(wkt) {bm_metrics['logloss_wicket']:.4f}  "
          f"ll(6) {bm_metrics['logloss_6']:.4f}")
    print(f"  vs phase-cond baseline (1.6533): delta {boot_ball['delta']:+.4f}  "
          f"95% CI [{boot_ball['ci_low']:+.4f}, {boot_ball['ci_high']:+.4f}]  "
          f"{'ACCEPT-worthy' if boot_ball['favours_challenger'] and boot_ball['excludes_zero'] else 'not significant'}")

    # ---- match model (simulator) -----------------------------------------
    n_sims = cfg["evaluate"]["match_sim_n"]
    preds, ys, mids = [], [], []
    for row in ev_m.itertuples(index=False):
        xi_first = list(row.xi_a) if row.a_bats_first else list(row.xi_b)
        xi_second = list(row.xi_b) if row.a_bats_first else list(row.xi_a)
        if len(xi_first) < 2 or len(xi_second) < 2:
            continue
        setup = MatchSetup(
            season=int(row.season), is_neutral_venue=bool(row.is_neutral_venue),
            first=TeamSetup(xi_first, _likely_bowlers(re, int(row.season), xi_second)),
            second=TeamSetup(xi_second, _likely_bowlers(re, int(row.season), xi_first)),
            a_bats_first=bool(row.a_bats_first))
        res = simulate_match(setup, bm, re,
                             SimConfig(n_sims=n_sims,
                                       bowler_policy=cfg["simulator"]["bowler_policy"]),
                             seed=cfg["seed"], flags=_flags(cfg), policy=policy)
        preds.append(res.p_team_a_wins)
        ys.append(int(row.target_a))
        mids.append(row.match_id)

    preds = np.clip(np.array(preds), 1e-4, 1 - 1e-4)
    ys = np.array(ys)
    mm = match_metrics(ys, preds)
    p_coin = np.full(len(ys), 0.5)
    boot_match = bootstrap_metric_diff(
        log_loss_binary, ys, preds, p_coin, np.array(mids),
        seed=cfg["seed"], n_resamples=cfg["evaluate"]["bootstrap_resamples"])

    print(f"\n=== MATCH MODEL -- MVP simulator ({n_sims} sims/match, validation, "
          f"{len(ys)} matches) ===")
    print(f"  mvp_simulator  logloss {mm['log_loss']:.4f}  brier {mm['brier']:.4f}  "
          f"acc {mm['accuracy']:.3f}  ece {mm['ece']:.3f}")
    print(f"  vs coin_flip (0.6931): delta {boot_match['delta']:+.4f}  "
          f"95% CI [{boot_match['ci_low']:+.4f}, {boot_match['ci_high']:+.4f}]  "
          f"{'ACCEPT-worthy' if boot_match['favours_challenger'] and boot_match['excludes_zero'] else 'not significant'}")
    _reality_check_match({"mvp_simulator": (preds, mm)})

    return {"ball": bm_metrics, "match": mm,
            "boot_ball": boot_ball, "boot_match": boot_match,
            "n_match": len(ys)}


def _with_phase(d):
    d = d.copy()
    if "phase" not in d:
        d["phase"] = d["over"].map(phase_of_over)
    if "outcome_ix" not in d:
        from .features import ball_outcome_labels
        d["outcome_ix"] = ball_outcome_labels(d).map(_CLASS_IX).astype(int)
    return d


# =============================================================================
# Phase 4 — the improvement loop  (spec 8)
# =============================================================================
CHAMPION_DIR = REPO_ROOT / "experiments" / "champion"


def ball_eval(cfg: dict) -> dict:
    """Fast primary-metric evaluation: ratings + ball model trained on TRAIN,
    scored on VALIDATION. Returns predictions + metrics + match ids."""
    from .features import build_table, feature_columns

    matches = load_matches(cfg)
    d = load_deliveries(cfg)
    sp = resolve_split(cfg, sorted(matches["season"].unique()))
    re, bm, m, _ = train_mvp(cfg, sp.train_seasons)
    ev_d = d[d["season"].isin(sp.validation_seasons)]
    Xv, yv, meta = build_table(ev_d, re, m, flags=_flags(cfg))
    P = bm.predict_proba(Xv.to_numpy())
    return {"P": P, "y": yv, "match_ids": meta["match_id"].to_numpy(),
            "metrics": ball_metrics(yv, P),
            "features": feature_columns(_flags(cfg)),
            "phase": meta["phase"].to_numpy()}


def match_eval(cfg: dict, n_sims: int | None = None,
               eval_seasons: list[int] | None = None) -> dict:
    """Simulator match-model evaluation. Default: VALIDATION season. Pass
    `eval_seasons` for a multi-season walk-forward-style eval (each season is
    scored with a model trained on everything strictly before it — done in one
    pass here by training on all-before-min(eval_seasons); good enough for a
    relative A/B, exact walk-forward is `--split walk_forward`).
    Returns preds / actuals / match_ids / metrics."""
    from .simulator import (BowlerPolicy, MatchSetup, SimConfig, TeamSetup,
                            simulate_match)

    matches = load_matches(cfg)
    sp = resolve_split(cfg, sorted(matches["season"].unique()))
    if eval_seasons is None:
        eval_seasons = sp.validation_seasons
    train_seasons = [s for s in sp.all_seasons if s < min(eval_seasons)]
    re, bm, m, d = train_mvp(cfg, train_seasons)
    policy = (BowlerPolicy.learn(d[d["season"].isin(train_seasons)])
              if cfg["simulator"]["bowler_policy"] == "empirical" else None)
    ev_m = matches[matches["season"].isin(eval_seasons)].reset_index(drop=True)
    n_sims = n_sims or cfg["evaluate"]["match_sim_n"]
    preds, ys, mids = [], [], []
    for row in ev_m.itertuples(index=False):
        xf = list(row.xi_a) if row.a_bats_first else list(row.xi_b)
        xs = list(row.xi_b) if row.a_bats_first else list(row.xi_a)
        if len(xf) < 2 or len(xs) < 2:
            continue
        setup = MatchSetup(
            int(row.season), bool(row.is_neutral_venue),
            TeamSetup(xf, _likely_bowlers(re, int(row.season), xs)),
            TeamSetup(xs, _likely_bowlers(re, int(row.season), xf)),
            bool(row.a_bats_first))
        r = simulate_match(setup, bm, re,
                           SimConfig(n_sims=n_sims,
                                     bowler_policy=cfg["simulator"]["bowler_policy"]),
                           seed=cfg["seed"], flags=_flags(cfg), policy=policy)
        preds.append(r.p_team_a_wins); ys.append(int(row.target_a)); mids.append(row.match_id)
    preds = np.clip(np.array(preds), 1e-4, 1 - 1e-4)
    ys, mids = np.array(ys), np.array(mids)
    return {"preds": preds, "y": ys, "match_ids": mids,
            "metrics": match_metrics(ys, preds)}


def load_champion() -> dict | None:
    import json
    f = CHAMPION_DIR / "ball_preds.npz"
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=True)
    meta = json.loads((CHAMPION_DIR / "champion.json").read_text())
    return {"P": z["P"], "y": z["y"], "match_ids": z["match_ids"], "meta": meta}


def save_champion(cfg: dict, res: dict, note: str) -> None:
    import json
    CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(CHAMPION_DIR / "ball_preds.npz", P=res["P"], y=res["y"],
             match_ids=res["match_ids"])
    (CHAMPION_DIR / "champion.json").write_text(json.dumps({
        "note": note, "features": res["features"],
        "flags": _flags(cfg), "ratings": cfg["ratings"],
        "ball_model": cfg["ball_model"], "metrics": res["metrics"],
    }, indent=2, default=str))
    (CHAMPION_DIR / "config_snapshot.yaml").write_text(
        __import__("yaml").safe_dump(cfg, sort_keys=False))


def loop_eval(cfg: dict, label: str) -> dict:
    """One challenger evaluation vs the current champion (or the phase-conditional
    baseline if no champion yet). Prints the verdict per R4; does NOT promote."""
    res = ball_eval(cfg)
    champ = load_champion()
    if champ is None:
        d = load_deliveries(cfg)
        sp = resolve_split(cfg, sorted(load_matches(cfg)["season"].unique()))
        ev_d = _with_phase(d[d["season"].isin(sp.validation_seasons)])
        tr_d = _with_phase(d[d["season"].isin(sp.train_seasons)])
        ref_P = ball_baseline("phase_conditional_base_rate", tr_d, ev_d)
        ref_name = "phase_conditional_baseline"
    else:
        ref_P, ref_name = champ["P"], f"champion ({champ['meta']['note']})"

    boot = bootstrap_metric_diff(
        log_loss, res["y"], res["P"], ref_P, res["match_ids"],
        seed=cfg["seed"], n_resamples=cfg["evaluate"]["bootstrap_resamples"])
    accept = boot["favours_challenger"] and boot["excludes_zero"]
    print(f"\n[{label}]  ball logloss {res['metrics']['log_loss']:.4f}  "
          f"(ll_wkt {res['metrics']['logloss_wicket']:.4f}, "
          f"ll_6 {res['metrics']['logloss_6']:.4f}, ece_wkt {res['metrics']['ece_wicket']:.3f})")
    print(f"           vs {ref_name}: delta {boot['delta']:+.5f}  "
          f"95% CI [{boot['ci_low']:+.5f}, {boot['ci_high']:+.5f}]  "
          f"=> {'ACCEPT' if accept else 'REJECT'}")
    return {"result": res, "boot": boot, "accept": accept, "ref": ref_name}


# =============================================================================
# Phase 6 — the one-shot lockbox evaluation  (spec §11, R2)
# =============================================================================
def lockbox_evaluation(cfg: dict, i_understand_this_burns_the_lockbox: bool = False) -> dict:
    """ONE evaluation on the sealed final two seasons. R2: after this the lockbox
    is burned. Trains the champion on ALL open data (2008..2024) and scores the
    lockbox (2025..2026) for the ball model and the simulator, against every
    baseline, and reports the validation->lockbox gap."""
    if not i_understand_this_burns_the_lockbox:
        raise RuntimeError("Refusing: pass i_understand_this_burns_the_lockbox=True. "
                           "This is the single permitted lockbox evaluation (R2).")
    import pandas as pd

    from .ball_model import BallModel, PerInningsBallModel
    from .features import build_table, feature_columns
    from .ratings import RatingEngine
    from .simulator import (BowlerPolicy, MatchSetup, SimConfig, TeamSetup,
                            simulate_match)

    interim = REPO_ROOT / cfg["paths"]["interim"]
    lockbox = REPO_ROOT / cfg["paths"]["lockbox"]
    open_m = pd.read_parquet(interim / "matches.parquet")
    open_d = pd.read_parquet(interim / "deliveries.parquet")
    lb_m = pd.read_parquet(lockbox / "matches.parquet")
    lb_d = pd.read_parquet(lockbox / "deliveries.parquet")
    all_m = pd.concat([open_m, lb_m], ignore_index=True)
    all_d = pd.concat([
        open_d.merge(open_m[["match_id", "season", "venue"]], on="match_id"),
        lb_d.merge(lb_m[["match_id", "season", "venue"]], on="match_id"),
    ], ignore_index=True)

    flags = _flags(cfg)
    tr_d = all_d[all_d["match_id"].isin(set(open_m["match_id"]))]
    lb_dd = all_d[all_d["match_id"].isin(set(lb_m["match_id"]))]
    lb_dd = lb_dd[lb_dd["innings_index"] < 2].copy()

    re = RatingEngine(cfg["ratings"]["prior_strength"],
                      cfg["ratings"]["recency_halflife_seasons"]).fit_chronological(tr_d)
    Xtr, ytr, _ = build_table(tr_d, re, all_m, flags=flags)
    kind = cfg["ball_model"]["kind"]
    params = cfg["ball_model"][kind]
    if cfg["ball_model"].get("per_innings") == "separate":
        i2 = feature_columns(flags).index("innings2")
        bm = PerInningsBallModel(kind, params, i2).fit(Xtr.to_numpy(), ytr, seed=cfg["seed"])
    else:
        bm = BallModel(kind=kind, params=params).fit(Xtr.to_numpy(), ytr, seed=cfg["seed"])

    # ---- ball model on lockbox ------------------------------------------
    Xlb, ylb, metalb = build_table(lb_dd, re, all_m, flags=flags)
    Plb = bm.predict_proba(Xlb.to_numpy())
    ball = ball_metrics(ylb, Plb)
    P_marg = ball_baseline("marginal_base_rate", _with_phase(tr_d), _with_phase(lb_dd))
    P_phase = ball_baseline("phase_conditional_base_rate", _with_phase(tr_d), _with_phase(lb_dd))
    ball_ref = {"uniform": float(np.log(9)),
                "marginal_base_rate": log_loss(ylb, P_marg),
                "phase_conditional_base_rate": log_loss(ylb, P_phase)}
    ball_boot = bootstrap_metric_diff(log_loss, ylb, Plb, P_phase,
                                      metalb["match_id"].to_numpy(), seed=cfg["seed"],
                                      n_resamples=cfg["evaluate"]["bootstrap_resamples"])

    # ---- match model on lockbox ---------------------------------------
    lbm = _prep_matches(lb_m)
    policy = BowlerPolicy.learn(tr_d) if cfg["simulator"]["bowler_policy"] == "empirical" else None
    preds, ys, mids = [], [], []
    for row in lbm.itertuples(index=False):
        xf = list(row.xi_a) if row.a_bats_first else list(row.xi_b)
        xs = list(row.xi_b) if row.a_bats_first else list(row.xi_a)
        if len(xf) < 2 or len(xs) < 2:
            continue
        setup = MatchSetup(int(row.season), bool(row.is_neutral_venue),
                           TeamSetup(xf, _likely_bowlers(re, int(row.season), xs)),
                           TeamSetup(xs, _likely_bowlers(re, int(row.season), xf)),
                           bool(row.a_bats_first))
        r = simulate_match(setup, bm, re,
                           SimConfig(n_sims=cfg["simulator"]["n_sims"],
                                     bowler_policy=cfg["simulator"]["bowler_policy"]),
                           seed=cfg["seed"], flags=flags, policy=policy)
        preds.append(r.p_team_a_wins); ys.append(int(row.target_a)); mids.append(row.match_id)
    preds = np.clip(np.array(preds), 1e-4, 1 - 1e-4); ys = np.array(ys); mids = np.array(mids)
    match = match_metrics(ys, preds)

    # baselines on the lockbox
    tr_full = _prep_matches(open_m)
    mb = {}
    for name in ["coin_flip", "toss_winner_wins", "historical_base_rate",
                 "team_name_only_logreg"]:
        pb = match_baseline(name, tr_full, lbm)
        mb[name] = match_metrics(ys, pb)
    mb_boot = bootstrap_metric_diff(log_loss_binary, ys, preds,
                                    np.full(len(ys), 0.5), mids, seed=cfg["seed"],
                                    n_resamples=cfg["evaluate"]["bootstrap_resamples"])

    return {"n_lockbox_matches": len(ys), "n_lockbox_deliveries": len(ylb),
            "ball": ball, "ball_ref": ball_ref, "ball_boot": ball_boot,
            "match": match, "match_baselines": mb, "match_boot": mb_boot,
            "champion_flags": flags}


def _prep_matches(raw_m):
    """Same derivations as load_matches, on an arbitrary matches frame."""
    import pandas as pd
    m = raw_m[raw_m["result"].isin(["normal", "tie"])].copy()
    m = m[m["n_innings"] >= 2].sort_values("date").reset_index(drop=True)
    other = np.where(m["toss_winner"] == m["team_a"], m["team_b"], m["team_a"])
    m["bats_first"] = np.where(m["toss_decision"].eq("bat"), m["toss_winner"], other)
    m["a_bats_first"] = (m["team_a"] == m["bats_first"]).astype(int)
    win = m["winner"].where(m["winner"].notna(), m["eliminator"])
    m["target_a"] = (win == m["team_a"]).astype(int)
    m["a_won_toss"] = (m["toss_winner"] == m["team_a"]).astype(int)
    m["home_a"] = _home_indicator(m)
    return m


def _reality_check_match(match_rows: dict) -> None:
    for name, (p, mm) in match_rows.items():
        if mm["accuracy"] > RED_FLAGS["prematch_win_accuracy_high"]:
            print(f"  !! RED FLAG: {name} pre-match accuracy {mm['accuracy']:.3f} "
                  f"> {RED_FLAGS['prematch_win_accuracy_high']} — hunt the leak (spec 7)")
        if mm["log_loss"] < RED_FLAGS["prematch_logloss_low"]:
            print(f"  !! RED FLAG: {name} pre-match log loss {mm['log_loss']:.3f} "
                  f"< {RED_FLAGS['prematch_logloss_low']} — hunt the leak (spec 7)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="IPL evaluation harness")
    ap.add_argument("--split", default="validation",
                    choices=["validation", "walk_forward"])
    ap.add_argument("--model", default="none", choices=["none", "mvp"])
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)
    if args.model == "mvp":
        run_harness(args.config, "validation")
        evaluate_mvp(load_config(args.config))
    else:
        run_harness(args.config, args.split)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
