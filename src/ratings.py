"""As-of-date player rating engine.  [spec 5]

MVP granularity is **as-of-season**: a rating for a match in season S is built
only from deliveries in seasons < S, exponentially decayed by (S - s). This is
strictly leak-free (R1) and fast. Within-season form and the batter "settling"
effect are deliberately out of scope here — they are loop ideas #1 and #7.

Ratings produced (all Bayesian-shrunk toward the phase league mean, spec 5):
    batter_sr_<phase>     runs per ball scored by the batter
    batter_wkt_<phase>    P(dismissal) per ball faced
    bowler_econ_<phase>   runs per ball conceded by the bowler
    bowler_wkt_<phase>    P(wicket) per ball bowled

A player with no history returns exactly the league mean (no special-casing).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import phase_of_over

STATUS = "implemented"

PHASES = ("powerplay", "middle", "death")


def shrink(observed_total: float, observed_count: float,
           league_mean: float, prior_strength: float) -> float:
    """Bayesian shrinkage toward the league mean (spec 5)."""
    return (observed_total + prior_strength * league_mean) / (
        observed_count + prior_strength)


def season_decay_weight(season: int, as_of_season: int, halflife: float) -> float:
    if halflife <= 0:
        return 1.0
    return 0.5 ** (max(0, as_of_season - season) / halflife)


@dataclass
class RatingEngine:
    prior_strength: float = 200.0
    recency_halflife_seasons: float = 3.0

    def fit_chronological(self, deliveries: pd.DataFrame) -> "RatingEngine":
        d = deliveries.copy()
        if "phase" not in d:
            d["phase"] = d["over"].map(phase_of_over)
        d["legal"] = (~d["is_wide"]).astype(int)          # a wide is not a ball faced
        d["bat_runs"] = d["runs_batter"].to_numpy()
        d["bowl_runs"] = d["runs_batter"] + d["wide_runs"] + d["noball_runs"]
        d["dismissal"] = d["is_wicket"].astype(int)
        # bowler is not charged with run-outs
        d["bowl_wkt"] = (d["is_wicket"] & ~d["wicket_is_runout"]).astype(int)

        bat = (d.groupby(["batter", "phase", "season"])
                 .agg(balls=("legal", "sum"), runs=("bat_runs", "sum"),
                      wkts=("dismissal", "sum")).reset_index()
                 .rename(columns={"batter": "player"}))
        bowl = (d.groupby(["bowler", "phase", "season"])
                  .agg(balls=("legal", "sum"), runs=("bowl_runs", "sum"),
                       wkts=("bowl_wkt", "sum")).reset_index()
                  .rename(columns={"bowler": "player"}))
        self._bat, self._bowl = bat, bowl

        # per-(phase, season) league aggregates — league means are computed
        # AS-OF (seasons strictly before the query season), never over the full
        # dataset. A full-dataset league mean is a temporal leak (it moves when
        # future matches are added) — the leakage test catches exactly this.
        self._lg_bat = bat.groupby(["phase", "season"])[["balls", "runs", "wkts"]].sum()
        self._lg_bowl = bowl.groupby(["phase", "season"])[["balls", "runs", "wkts"]].sum()
        self._fitted_seasons = sorted(d["season"].unique())
        self._league_cache: dict = {}

        # per-(venue, season) scoring rate — for the venue-par feature (idea #6)
        if "venue" in d.columns:
            self._venue = d.groupby(["venue", "season"]).agg(
                balls=("legal", "sum"), runs=("runs_total", "sum"))
        else:
            self._venue = None
        self._venue_cache: dict = {}
        return self

    def venue_rpb_as_of(self, as_of_season: int) -> dict:
        """venue -> runs per ball, from seasons strictly before `as_of_season`."""
        if self._venue is None:
            return {}
        key = int(as_of_season)
        if key in self._venue_cache:
            return self._venue_cache[key]
        v = self._venue[self._venue.index.get_level_values("season") < key]
        g = v.groupby(level="venue")[["balls", "runs"]].sum()
        out = (g["runs"] / g["balls"].clip(lower=1)).to_dict()
        self._venue_cache[key] = out
        return out

    def league_row(self, phase: str, as_of_season: int | None = None) -> dict:
        """Phase league means from seasons strictly before `as_of_season`
        (or over all fitted seasons if None — only safe outside evaluation)."""
        key = (phase, as_of_season)
        if key in self._league_cache:
            return self._league_cache[key]
        b = self._lg_bat.loc[phase]
        o = self._lg_bowl.loc[phase]
        if as_of_season is not None:
            b = b[b.index < as_of_season]
            o = o[o.index < as_of_season]
        row = {
            "batter_sr": b["runs"].sum() / max(1.0, b["balls"].sum()),
            "batter_wkt": b["wkts"].sum() / max(1.0, b["balls"].sum()),
            "bowler_econ": o["runs"].sum() / max(1.0, o["balls"].sum()),
            "bowler_wkt": o["wkts"].sum() / max(1.0, o["balls"].sum()),
        }
        self._league_cache[key] = row
        return row

    # ------------------------------------------------------------------ #
    def _decayed(self, tbl: pd.DataFrame, as_of_season: int) -> pd.DataFrame:
        past = tbl[tbl["season"] < as_of_season].copy()
        if past.empty:
            return pd.DataFrame(columns=["player", "phase", "balls", "runs", "wkts"])
        w = 0.5 ** ((as_of_season - past["season"]) / self.recency_halflife_seasons)
        for c in ("balls", "runs", "wkts"):
            past[c] = past[c] * w
        return past.groupby(["player", "phase"])[["balls", "runs", "wkts"]].sum().reset_index()

    def table_as_of(self, as_of_season: int) -> pd.DataFrame:
        """One row per (player, phase) with the four shrunk ratings. Players with
        no prior history simply don't appear — callers fall back to league mean
        via :meth:`league_row`. Cached per season (R6-safe: pure function of the
        fitted data)."""
        as_of_season = int(as_of_season)
        cache = getattr(self, "_table_cache", None)
        if cache is None:
            cache = self._table_cache = {}
        if as_of_season in cache:
            return cache[as_of_season]

        b = self._decayed(self._bat, as_of_season).rename(
            columns={"runs": "b_runs", "balls": "b_balls", "wkts": "b_wkts"})
        o = self._decayed(self._bowl, as_of_season).rename(
            columns={"runs": "o_runs", "balls": "o_balls", "wkts": "o_wkts"})
        t = b.merge(o, on=["player", "phase"], how="outer").fillna(0.0)
        k = self.prior_strength
        lg = {ph: self.league_row(ph, as_of_season) for ph in PHASES}
        for metric, (num, balls) in {
            "batter_sr": ("b_runs", "b_balls"), "batter_wkt": ("b_wkts", "b_balls"),
            "bowler_econ": ("o_runs", "o_balls"), "bowler_wkt": ("o_wkts", "o_balls"),
        }.items():
            prior = t["phase"].map(lambda p, m=metric: lg[p][m]).to_numpy()
            t[metric] = (t[num].to_numpy() + k * prior) / (t[balls].to_numpy() + k)
        cols = ["player", "phase", "batter_sr", "batter_wkt", "bowler_econ", "bowler_wkt"]
        out = t[cols].reset_index(drop=True)
        cache[as_of_season] = out
        return out
