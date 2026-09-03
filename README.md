# Self-Improving IPL Prediction System

A roster-based IPL match predictor. One ball-outcome model; match win probability
comes from Monte Carlo simulation of that model (never a separate classifier).
Built spec-first: see [`IPL_MASTER_PROMPT.md`](IPL_MASTER_PROMPT.md).

## Predict a match in three commands

```bash
python make.py ingest                          # raw Cricsheet zip -> clean parquet, lockbox sealed
python -m src.predict fixtures/example.json     # -> P(win), projected score, next-ball dist, confidence
python -m src.update match.json --mode refresh  # after the match: fold it in, ratings recompute
```

`src/predict.py` also takes `--explain` (team rating differentials driving the
sim), `--log` (append to `experiments/predictions.jsonl` for an out-of-sample
track record), `--win-prob-curve --match-id <id>`, and `--sims N`.
`python make.py scorecard` reports running log loss / Brier / calibration over
the logged predictions.

### Fixture format (spec §9)

```json
{ "date": "2027-04-12", "venue": "...", "team_a": "...", "team_b": "...",
  "xi_a": ["...11-12 names..."], "xi_b": ["..."],
  "toss_winner": "...", "toss_decision": "field", "live_state": null }
```

`live_state` (optional) carries `innings/over/ball/score/wickets/target/striker/
bowler/striker_balls_faced` for an in-play prediction.

## Layout

| Path | Role |
|---|---|
| `src/features.py` | ball-state -> feature vector — **single source of truth** |
| `src/ratings.py` | as-of-date player ratings, Bayesian shrinkage (cold-start safe) |
| `src/ball_model.py` | multiclass next-ball outcome model |
| `src/simulator.py` | Monte Carlo match simulator → win probability, score dist |
| `src/evaluate.py` | the harness: chronological splits, 5 baselines, bootstrap CI |
| `src/predict.py` / `src/update.py` | live CLI / post-match feedback |
| `configs/base.yaml` | every hyperparameter and switch |
| `experiments/LEDGER.md` | append-only experiment log |

## Rules that invalidate the work if broken

R1 no temporal leakage · R2 lockbox sealed until Phase 6 · R3 chronological
splits only · R4 improvements must beat the bootstrap CI · R5 report honestly ·
R6 determinism (every run takes a seed) · R7 one change per iteration.

## Dev

```bash
pip install -r requirements.txt
python make.py test      # or: make test
python make.py lint
```

Requires Python 3.11+. `make` targets mirror `make.py` for non-Windows hosts.

## Status

All 6 phases complete. Champion **v3**; lockbox (2025–26) burned once.

| | LOCKBOX 2025–26 | best baseline | verdict |
|---|---|---|---|
| ball-outcome log loss | **1.6329** | 1.6567 phase-conditional | beats it, CI excludes 0, no overfit |
| pre-match win log loss | **0.7059** | 0.6851 bat-first base rate | **loses** — no edge |
| pre-match win accuracy | **0.500** | 0.569 bat-first base rate | coin flip |

The ball model is a real, calibrated, generalising improvement. **The pre-match
win predictor has no edge out of sample** — use the base rate (bat-first team
~57%) for a pre-match lean. The in-play win probability is informative deep in a
chase. Full analysis: [`FINDINGS.md`](FINDINGS.md). Experiment history incl. every
rejected change: [`experiments/LEDGER.md`](experiments/LEDGER.md).

24 validation evaluations performed (the multiple-comparisons denominator).
