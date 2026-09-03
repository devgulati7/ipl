"""Post-match feedback ingestion + prediction logging.  [spec 10]

    python -m src.update match.json --mode refresh    # recompute ratings, keep model
    python -m src.update match.json --mode retrain     # full retrain of the live model
    python -m src.update --scorecard                   # report over logged predictions

Prediction logging (experiments/predictions.jsonl) runs from day one: log the
prediction BEFORE a match, the outcome AFTER. That out-of-sample track record is
worth more than any backtest.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import REPO_ROOT, load_config

PRED_LOG = REPO_ROOT / "experiments" / "predictions.jsonl"


# --------------------------------------------------------------------------- #
def validate_match(payload: dict) -> list[str]:
    """-> list of validation errors; empty list == accept. Reject malformed
    input rather than silently corrupting the training set (spec 10)."""
    errs = []
    info = payload.get("info", {})
    if not info:
        errs.append("missing 'info' block")
        return errs
    if info.get("match_type") != "T20":
        errs.append(f"match_type is {info.get('match_type')!r}, expected 'T20'")
    if "Indian Premier League" not in json.dumps(info.get("event", {})):
        errs.append("event is not the Indian Premier League")
    teams = info.get("teams", [])
    if len(teams) != 2:
        errs.append(f"expected 2 teams, got {len(teams)}")
    innings = payload.get("innings", [])
    if not innings:
        errs.append("no innings data")
    for i, inn in enumerate(innings):
        overs = inn.get("overs", [])
        for ov in overs:
            for d in ov.get("deliveries", []):
                if "batter" not in d or "bowler" not in d or "runs" not in d:
                    errs.append(f"innings {i}: malformed delivery {d}")
                    break
    if not info.get("dates"):
        errs.append("missing dates")
    return errs


def ingest_completed_match(path: str, mode: str = "refresh",
                           config_path: str | None = None) -> dict:
    from .ingest import run as ingest_run

    cfg = load_config(config_path)
    src = Path(path)
    payload = json.loads(src.read_text(encoding="utf-8"))
    errs = validate_match(payload)
    if errs:
        raise ValueError("match rejected:\n  - " + "\n  - ".join(errs))

    raw_json_dir = REPO_ROOT / cfg["paths"]["raw"] / "ipl_json"
    raw_json_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_json_dir / src.name
    dest.write_text(json.dumps(payload), encoding="utf-8")

    ingest_run(config_path)                                # raw -> interim (re-parse)

    if mode == "retrain":
        from .predict import train_and_cache
        train_and_cache(cfg, force=True)
        action = "retrained live model"
    else:
        # 'refresh' -> ratings are recomputed inside train_and_cache lazily on
        # next predict; drop the cache so it rebuilds with the new match.
        from .predict import LIVE_CACHE
        LIVE_CACHE.unlink(missing_ok=True)
        action = "cache invalidated; ratings refresh on next predict"
    return {"ingested": src.name, "mode": mode, "action": action}


# --------------------------------------------------------------------------- #
def log_prediction(record: dict, path: Path | None = None) -> None:
    path = path or PRED_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"logged_at": datetime.now(timezone.utc).isoformat(), **record}
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def record_outcome(match_id: str, winner: str, path: Path | None = None) -> bool:
    """Attach the actual result to the most recent prediction for match_id."""
    path = path or PRED_LOG
    if not path.exists():
        return False
    lines = path.read_text(encoding="utf-8").splitlines()
    for i in range(len(lines) - 1, -1, -1):
        rec = json.loads(lines[i])
        if rec.get("match_id") == match_id and "actual_winner" not in rec:
            rec["actual_winner"] = winner
            rec["outcome_logged_at"] = datetime.now(timezone.utc).isoformat()
            lines[i] = json.dumps(rec)
            path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return True
    return False


# --------------------------------------------------------------------------- #
def scorecard(path: Path | None = None) -> str:
    """`make scorecard` — running metrics over logged predictions (spec 10)."""
    from .evaluate import (COIN_FLIP_LOGLOSS, brier_binary,
                           expected_calibration_error, log_loss_binary,
                           reliability_table)

    path = path or PRED_LOG
    if not path.exists():
        return "(no predictions logged yet — experiments/predictions.jsonl absent)"
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = [r for r in recs if r.get("actual_winner") and "p_a" in r]
    if not done:
        return f"({len(recs)} prediction(s) logged, none with a recorded outcome yet)"

    p = np.array([r["p_a"] for r in done])
    y = np.array([1 if r["actual_winner"] == r["team_a"] else 0 for r in done])
    p = np.clip(p, 1e-4, 1 - 1e-4)

    L = [f"SCORECARD — {len(done)} completed predictions "
         f"({recs[0].get('logged_at', '?')[:10]} .. {done[-1].get('logged_at','?')[:10]})",
         "",
         f"  log loss       {log_loss_binary(y, p):.4f}   (coin flip {COIN_FLIP_LOGLOSS:.4f})",
         f"  Brier          {brier_binary(y, p):.4f}   (coin flip 0.2500)",
         f"  accuracy       {((p >= .5).astype(int) == y).mean():.3f}",
         f"  calibration ECE {expected_calibration_error(y, p):.4f}",
         "",
         "  reliability (predicted P(team_a) vs observed):"]
    rt = reliability_table(y, p, n_bins=5)
    for _, row in rt.iterrows():
        if row["n"]:
            L.append(f"    {row['bin']}  n={int(row['n']):3d}  pred {row['predicted']:.2f}  "
                     f"obs {row['observed']:.2f}")
    ball_logged = [r for r in done if r.get("ball_logloss") is not None]
    if ball_logged:
        bl = np.mean([r["ball_logloss"] for r in ball_logged])
        L.append(f"\n  ball-level log loss (where logged): {bl:.4f}")
    return "\n".join(L)


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Ingest a completed match / scorecard")
    ap.add_argument("match", nargs="?", help="Cricsheet JSON of a completed match")
    ap.add_argument("--mode", choices=["refresh", "retrain"], default="refresh")
    ap.add_argument("--scorecard", action="store_true")
    ap.add_argument("--record-outcome", nargs=2, metavar=("MATCH_ID", "WINNER"))
    ap.add_argument("--config", default=None)
    args = ap.parse_args(argv)

    if args.scorecard:
        print(scorecard())
        return 0
    if args.record_outcome:
        ok = record_outcome(*args.record_outcome)
        print("outcome recorded" if ok else "no matching pending prediction")
        return 0 if ok else 1
    if not args.match:
        ap.error("provide a match JSON, or --scorecard / --record-outcome")
    result = ingest_completed_match(args.match, args.mode, args.config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
