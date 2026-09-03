"""raw Cricsheet JSON -> interim parquet, with alias/venue/name normalisation.  [spec 3, 4]

Contract:
    * one chronological pass; no future information touched (R1)
    * every unmapped team / venue is LOGGED to data/interim/unmapped_*.txt,
      never silently dropped
    * outputs (train+validation only, seasons <= last non-lockbox season):
        data/interim/matches.parquet
        data/interim/deliveries.parquet
        data/interim/people.parquet
    * the final two seasons are written to data/LOCKBOX/ and excluded from every
      interim artifact (R2). They are not summarised here.

Run:  python -m src.ingest      (or:  python make.py ingest)
"""
from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

from .config import REPO_ROOT, load_config, load_yaml

STATUS = "implemented"

ARCHIVE_NAME = "ipl_json.zip"
EXTRACT_DIRNAME = "ipl_json"

# Canonical venues located outside India -> neutral venue (home advantage n/a).
OVERSEAS_VENUES = {
    "Kingsmead", "New Wanderers Stadium", "Newlands", "SuperSport Park",
    "St George's Park", "Buffalo Park", "De Beers Diamond Oval",
    "OUTsurance Oval", "Dubai International Cricket Stadium",
    "Sharjah Cricket Stadium", "Sheikh Zayed Stadium",
}
OVERSEAS_CITIES = {
    "East London", "Kimberley", "Durban", "Johannesburg", "Cape Town",
    "Bloemfontein", "Centurion", "Port Elizabeth", "Dubai", "Sharjah",
    "Abu Dhabi",
}

# retired hurt: batter may return -> NOT a dismissal. Everything else is.
NON_DISMISSAL_WICKET_KINDS = {"retired hurt"}


# --------------------------------------------------------------------------- #
# normalisation helpers
# --------------------------------------------------------------------------- #
def _load_maps():
    t = load_yaml("team_aliases")
    v = load_yaml("venue_aliases")
    p = load_yaml("player_aliases")
    venue_alias = v.get("aliases", {})
    venue_known = (set(venue_alias) | set(venue_alias.values())
                   | set(v.get("known", []) or []) | set(v.get("keep_separate", []) or []))
    return {
        "team_rename": {**t.get("aliases", {}), **t.get("defunct_aliases", {})},
        "current_teams": set(t.get("current", {})),
        "defunct_teams": set(t.get("defunct", [])),
        "venue": venue_alias,
        "venue_known": venue_known,
        "player": p.get("aliases", {}) or {},
    }


def canonical_team(name: str, maps: dict) -> str:
    return maps["team_rename"].get(name, name)


def canonical_venue(raw: str, maps: dict) -> str:
    return maps["venue"].get(raw, raw)


def canonical_player(name: str, maps: dict) -> str:
    return maps["player"].get(name, name)


def canonical_season(dates: list[str]) -> int:
    """IPL never straddles a calendar year — the year of the first match is the
    season (handles Cricsheet's '2007/08', '2009/10', '2020/21' labels)."""
    return int(min(dates)[:4])


def normalise_team(name: str, alias_map: dict | None = None) -> str:
    alias_map = alias_map or _load_maps()["team_rename"]
    return alias_map.get(name, name)


# --------------------------------------------------------------------------- #
# archive handling
# --------------------------------------------------------------------------- #
def download_cricsheet(dest_dir: Path, url: str) -> Path:
    import urllib.request

    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / ARCHIVE_NAME
    if not zip_path.exists():
        urllib.request.urlretrieve(url, zip_path)
    return zip_path


def extract_archive(zip_path: Path) -> Path:
    out = zip_path.parent / EXTRACT_DIRNAME
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".json")]
        if len(list(out.glob("*.json"))) != len(names):
            zf.extractall(out)
    return out


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def _delivery_rows(match_id: str, info: dict, innings: list, maps: dict) -> list[dict]:
    rows: list[dict] = []
    for inn_idx, inn in enumerate(innings):
        batting_team = canonical_team(inn["team"], maps)
        others = [canonical_team(t, maps) for t in info["teams"]
                  if canonical_team(t, maps) != batting_team]
        bowling_team = others[0] if others else None
        target = inn.get("target", {}) or {}
        legal = 0
        for over in inn.get("overs", []):
            over_no = over["over"]
            for ball_no, d in enumerate(over["deliveries"], start=1):
                extras = d.get("extras", {}) or {}
                is_wide = "wides" in extras
                is_noball = "noballs" in extras
                legal_delivery = not (is_wide or is_noball)
                if legal_delivery:
                    legal += 1
                wkts = d.get("wickets", []) or []
                dismissals = [w for w in wkts
                              if w["kind"] not in NON_DISMISSAL_WICKET_KINDS]
                rows.append({
                    "match_id": match_id,
                    "innings_index": inn_idx,
                    "batting_team": batting_team,
                    "bowling_team": bowling_team,
                    "over": over_no,
                    "ball_in_over": ball_no,
                    "legal_ball_in_innings": legal,
                    "batter": canonical_player(d["batter"], maps),
                    "non_striker": canonical_player(d["non_striker"], maps),
                    "bowler": canonical_player(d["bowler"], maps),
                    "runs_batter": d["runs"]["batter"],
                    "runs_extras": d["runs"]["extras"],
                    "runs_total": d["runs"]["total"],
                    "wide_runs": extras.get("wides", 0),
                    "noball_runs": extras.get("noballs", 0),
                    "bye_runs": extras.get("byes", 0),
                    "legbye_runs": extras.get("legbyes", 0),
                    "penalty_runs": extras.get("penalty", 0),
                    "is_wide": is_wide,
                    "is_noball": is_noball,
                    "is_legal_delivery": legal_delivery,
                    "is_wicket": len(dismissals) > 0,
                    "n_wickets_on_ball": len(dismissals),
                    "wicket_kind": dismissals[0]["kind"] if dismissals else None,
                    "player_out": (canonical_player(dismissals[0]["player_out"], maps)
                                   if dismissals else None),
                    "wicket_is_runout": bool(dismissals) and dismissals[0]["kind"] == "run out",
                    "has_replacement": "replacements" in d,
                    "replacement_json": (json.dumps(d["replacements"])
                                         if "replacements" in d else None),
                    "target_runs": target.get("runs"),
                    "target_overs": target.get("overs"),
                })
    return rows


def parse_match(path: Path, maps: dict) -> tuple[dict, list[dict], dict]:
    j = json.loads(path.read_text(encoding="utf-8"))
    info = j["info"]
    match_id = path.stem
    season = canonical_season(info["dates"])
    teams = [canonical_team(t, maps) for t in info["teams"]]
    venue_raw = info.get("venue", "")
    venue = canonical_venue(venue_raw, maps)
    city = info.get("city")
    outcome = info.get("outcome", {}) or {}
    by = outcome.get("by", {}) or {}
    toss = info.get("toss", {}) or {}
    innings = j.get("innings", [])

    neutral = (venue in OVERSEAS_VENUES) or (city in OVERSEAS_CITIES)

    match_row = {
        "match_id": match_id,
        "date": min(info["dates"]),
        "season": season,
        "city": city,
        "venue": venue,
        "venue_raw": venue_raw,
        "team_a": teams[0],
        "team_b": teams[1] if len(teams) > 1 else None,
        "toss_winner": canonical_team(toss.get("winner", ""), maps) or None,
        "toss_decision": toss.get("decision"),
        "winner": canonical_team(outcome.get("winner", ""), maps) or None,
        "win_by_runs": by.get("runs"),
        "win_by_wickets": by.get("wickets"),
        "result": outcome.get("result", "normal"),
        "method": outcome.get("method"),
        "eliminator": canonical_team(outcome.get("eliminator", ""), maps) or None,
        "player_of_match": (info.get("player_of_match") or [None])[0],
        "n_innings": len(innings),
        "is_super_over": len(innings) > 2,
        "is_dl": outcome.get("method") == "D/L",
        "is_no_result": outcome.get("result") == "no result",
        "is_tie": outcome.get("result") == "tie",
        "is_neutral_venue": bool(neutral),
        "covid_era": season in (2020, 2021),
        "impact_player_era": season >= 2023,
        "event_stage": info.get("event", {}).get("stage"),
        "match_number": info.get("event", {}).get("match_number"),
        "balls_per_over": info.get("balls_per_over", 6),
        "overs_scheduled": info.get("overs"),
    }

    # playing XIs (as-recorded — includes actual lineups, not inferred)
    players = info.get("players", {})
    for slot, raw_team in zip(("xi_a", "xi_b"), info["teams"]):
        match_row[slot] = [canonical_player(p, maps) for p in players.get(raw_team, [])]

    deliveries = _delivery_rows(match_id, info, innings, maps)
    registry = info.get("registry", {}).get("people", {})
    people = {canonical_player(name, maps): pid for name, pid in registry.items()}
    return match_row, deliveries, people


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def run(config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    raw_dir = REPO_ROOT / cfg["paths"]["raw"]
    interim_dir = REPO_ROOT / cfg["paths"]["interim"]
    lockbox_dir = REPO_ROOT / cfg["paths"]["lockbox"]
    interim_dir.mkdir(parents=True, exist_ok=True)
    lockbox_dir.mkdir(parents=True, exist_ok=True)

    zip_path = raw_dir / ARCHIVE_NAME
    if not zip_path.exists():
        zip_path = download_cricsheet(raw_dir, cfg["data"]["cricsheet_archive_url"])
    json_dir = extract_archive(zip_path)

    maps = _load_maps()
    files = sorted(json_dir.glob("*.json"))

    match_rows, delivery_rows = [], []
    people: dict[str, str] = {}
    unmapped_teams, unmapped_venues = Counter(), Counter()
    anomalies: list[str] = []

    known_teams = maps["current_teams"] | maps["defunct_teams"]

    for path in files:
        try:
            mrow, drows, ppl = parse_match(path, maps)
        except Exception as exc:  # noqa: BLE001 — record and continue
            anomalies.append(f"{path.name}: parse error {exc!r}")
            continue
        for t in (mrow["team_a"], mrow["team_b"]):
            if t and t not in known_teams:
                unmapped_teams[t] += 1
        if mrow["venue_raw"] == "":
            anomalies.append(f"{path.name}: empty venue")
        if not drows:
            anomalies.append(f"{path.name}: no deliveries")
        decided = (mrow["winner"] is not None or mrow["is_no_result"]
                   or mrow["eliminator"] is not None)
        if not decided:
            anomalies.append(f"{path.name}: undecided (result={mrow['result']}, "
                             f"no winner/eliminator)")
        match_rows.append(mrow)
        delivery_rows.extend(drows)
        people.update(ppl)

    matches = pd.DataFrame(match_rows).sort_values(["date", "match_id"]).reset_index(drop=True)
    deliveries = pd.DataFrame(delivery_rows)
    # chronological delivery order via match date then within-match sequence
    date_of = matches.set_index("match_id")["date"]
    deliveries["_date"] = deliveries["match_id"].map(date_of)
    deliveries = deliveries.sort_values(
        ["_date", "match_id", "innings_index", "over", "ball_in_over"]
    ).drop(columns="_date").reset_index(drop=True)

    # unmapped venue: a raw spelling that is not recognised at all
    for raw in sorted(set(matches["venue_raw"])):
        if raw and raw not in maps["venue_known"]:
            unmapped_venues[raw] = int((matches["venue_raw"] == raw).sum())

    # ---- lockbox seal (R2) ----------------------------------------------------
    lockbox_seasons = [int(s) for s in sorted(matches["season"].unique())][
        -cfg["splits"]["lockbox_n_seasons"]:]
    is_lb = matches["season"].isin(lockbox_seasons)
    lb_match_ids = set(matches.loc[is_lb, "match_id"])

    matches_open = matches.loc[~is_lb].reset_index(drop=True)
    deliv_open = deliveries.loc[~deliveries["match_id"].isin(lb_match_ids)].reset_index(drop=True)
    matches_lb = matches.loc[is_lb].reset_index(drop=True)
    deliv_lb = deliveries.loc[deliveries["match_id"].isin(lb_match_ids)].reset_index(drop=True)

    # people table — identity mapping spans all matches, but season spans and
    # ball counts are computed from OPEN data only (R2: no lockbox statistics).
    seasons_by_person = (
        deliv_open.melt(id_vars=["match_id"],
                        value_vars=["batter", "bowler", "non_striker"],
                        value_name="player")[["match_id", "player"]]
        .merge(matches_open[["match_id", "season"]], on="match_id")
        .groupby("player")["season"].agg(["min", "max", "count"])
    )
    people_df = pd.DataFrame(
        [{"player": n, "cricsheet_id": pid} for n, pid in sorted(people.items())]
    ).merge(seasons_by_person, left_on="player", right_index=True, how="left")
    people_df = people_df.rename(columns={"min": "first_season", "max": "last_season",
                                          "count": "balls_involved_open"})

    # bridge to ESPNcricinfo ids via the Cricsheet register (enables an attribute
    # scrape later). Attribute columns stay null until that scrape runs.
    reg_path = raw_dir / "cricsheet_people.csv"
    if reg_path.exists():
        reg = pd.read_csv(reg_path, usecols=["identifier", "key_cricinfo"], dtype=str)
        people_df = people_df.merge(
            reg.rename(columns={"identifier": "cricsheet_id"}),
            on="cricsheet_id", how="left")
    else:
        people_df["key_cricinfo"] = None
    for col in ["batting_hand", "bowling_hand", "bowling_type", "dob"]:
        people_df[col] = None

    matches_open.to_parquet(interim_dir / "matches.parquet", index=False)
    deliv_open.to_parquet(interim_dir / "deliveries.parquet", index=False)
    people_df.to_parquet(interim_dir / "people.parquet", index=False)
    matches_lb.to_parquet(lockbox_dir / "matches.parquet", index=False)
    deliv_lb.to_parquet(lockbox_dir / "deliveries.parquet", index=False)
    (lockbox_dir / "SEALED.txt").write_text(
        "R2: sealed until Phase 6. Seasons "
        f"{lockbox_seasons}. {len(matches_lb)} matches, {len(deliv_lb)} deliveries.\n"
        "Do not train on, evaluate on, or compute statistics from this directory.\n",
        encoding="utf-8",
    )

    # ---- logs ---------------------------------------------------------------
    (interim_dir / "unmapped_teams.txt").write_text(
        "\n".join(f"{c}\t{n}" for c, n in unmapped_teams.most_common()) or "(none)\n",
        encoding="utf-8")
    (interim_dir / "unmapped_venues.txt").write_text(
        "\n".join(f"{c}\t{n}" for c, n in unmapped_venues.most_common()) or "(none)\n",
        encoding="utf-8")
    (interim_dir / "anomalies.txt").write_text(
        "\n".join(anomalies) or "(none)\n", encoding="utf-8")

    summary = {
        "matches_total": len(matches),
        "matches_open": len(matches_open),
        "matches_lockbox": len(matches_lb),
        "deliveries_open": len(deliv_open),
        "deliveries_lockbox": len(deliv_lb),
        "date_range_open": (matches_open["date"].min(), matches_open["date"].max()),
        "seasons_open": [int(s) for s in sorted(matches_open["season"].unique())],
        "lockbox_seasons": lockbox_seasons,
        "people": len(people_df),
        "unmapped_teams": dict(unmapped_teams),
        "unmapped_venues": dict(unmapped_venues),
        "n_anomalies": len(anomalies),
    }
    _print_summary(summary)
    return summary


def _print_summary(s: dict) -> None:
    print("\n=== INGEST SUMMARY ===")
    print(f"matches parsed        : {s['matches_total']}  "
          f"(open {s['matches_open']}, lockbox {s['matches_lockbox']} - sealed)")
    print(f"deliveries (open)     : {s['deliveries_open']:,}")
    print(f"date range (open)     : {s['date_range_open'][0]} .. {s['date_range_open'][1]}")
    print(f"seasons (open)        : {s['seasons_open']}")
    print(f"lockbox seasons       : {s['lockbox_seasons']}  (R2 - not summarised)")
    print(f"people in registry    : {s['people']}")
    print(f"unmapped teams        : {s['unmapped_teams'] or '(none)'}")
    print(f"unmapped venues       : {s['unmapped_venues'] or '(none)'}")
    print(f"anomalies             : {s['n_anomalies']}  (see data/interim/anomalies.txt)")


if __name__ == "__main__":
    run()
