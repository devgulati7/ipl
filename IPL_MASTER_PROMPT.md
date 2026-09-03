# MASTER PROMPT — Self-Improving IPL Prediction System

> Paste this whole document into Claude Code as your opening message.
> Then say: `Begin with Phase 0.`

---

## 0. YOUR ROLE

You are building a production IPL prediction system that I will use during IPL 2027 and beyond. You will not build it in one pass. You will build a **minimum viable version plus a rigorous evaluation harness**, and then run an **autonomous improvement loop** against that harness until the model stops getting better.

The harness matters more than the model. A mediocre model with an honest harness converges to a good model. A clever model with a sloppy harness converges to self-deception. If you must choose where to spend effort, spend it on the harness.

You will be judged on whether the system's reported numbers hold up on data it has never seen. Not on how good the numbers look.

---

## 1. WHAT THE SYSTEM MUST DO

Two prediction tasks, served by **one underlying model**.

### Task A — Next-ball outcome
Given the live state of a match, output a probability distribution over the outcome of the delivery about to be bowled:

```
{ 0, 1, 2, 3, 4, 6, wicket, wide, no_ball }
```

(Treat 5 runs and other rarities as their own tiny class or fold into the nearest; document the choice. Byes and leg-byes: model separately from bat runs, since they attach to the batter differently.)

### Task B — Match winner
Given both playing XIs, venue, toss, and optionally the live state, output `P(team A wins)`.

**Task B is derived from Task A by Monte Carlo simulation.** Do not train a separate match-level classifier as the primary system. Simulate the remainder of the match ball by ball, N times (N ≥ 10,000, configurable), and count wins. This guarantees the two predictions are mutually consistent, gives a live win probability that updates every delivery, and yields a projected score distribution as a by-product.

You **may** train a separate direct match-level classifier as a *baseline to beat* and as a *sanity cross-check*. If the simulator's pre-match probabilities diverge wildly from the direct classifier's, that is a bug signal — investigate, do not paper over it.

---

## 2. NON-NEGOTIABLE RULES

Violating any of these invalidates the work. Re-read this section at the start of every loop iteration.

**R1 — No temporal leakage.** Every feature for a ball bowled at time T must be computable using only information available strictly before T. Player ratings, team form, venue par scores, everything. The safest implementation is a single chronological pass that snapshots state *before* folding in each match's data. Write an automated leakage test (Section 7) and run it every iteration.

**R2 — The lockbox is sealed.** The final two seasons of data are the lockbox. You may not train on it, evaluate on it, look at it, or compute summary statistics from it until Phase 6. If you evaluate on the lockbox more than once, it is burned and you must report it as burned.

**R3 — Chronological splits only.** Never `shuffle=True`. Never random k-fold. Splits are by season, always.

**R4 — Improvements must beat noise.** A change is accepted only if its metric improvement exceeds the bootstrap confidence interval of the difference (Section 8). "The number went down" is not evidence.

**R5 — Report honestly.** If a metric is bad, say so. If a change failed, log it as failed. If you suspect a leak, halt and investigate before continuing. Never tune a metric you are also reporting as a headline result without disclosing that.

**R6 — Determinism.** Every run takes a seed. Same seed, same data, same code produces identical numbers. If it does not, fix that before anything else.

**R7 — One change per iteration.** If you change three things and the metric improves, you have learned nothing about which one helped.

---

## 3. DATA

### Source
Primary: **Cricsheet** (`cricsheet.org`) ball-by-ball JSON for all IPL matches. It includes actual playing XIs, which inferred lineups do not. Download the IPL archive.

Secondary/optional: Kaggle "IPL Complete Dataset" (`matches.csv` + `deliveries.csv`) as a cross-check on parsing. If the two disagree on a match, trust Cricsheet and log the discrepancy.

Also ingest, if obtainable: player registry with batting hand, bowling hand, bowling type (pace/off-spin/leg-spin/left-arm-orthodox/left-arm-wrist), and date of birth.

### The ten current franchises
```
Chennai Super Kings        CSK
Mumbai Indians            MI
Royal Challengers Bengaluru RCB
Kolkata Knight Riders     KKR
Sunrisers Hyderabad       SRH
Delhi Capitals            DC
Punjab Kings              PBKS
Rajasthan Royals          RR
Gujarat Titans            GT
Lucknow Super Giants      LSG
```

### Franchise aliasing — you must handle this
Historical data uses defunct names. Build an explicit alias map:

```
Delhi Daredevils            -> Delhi Capitals
Kings XI Punjab             -> Punjab Kings
Royal Challengers Bangalore -> Royal Challengers Bengaluru
```

Treat these as **separate, now-defunct entities** (do not merge into any current team):
```
Deccan Chargers, Pune Warriors India, Kochi Tuskers Kerala,
Gujarat Lions, Rising Pune Supergiant(s)
```
Their matches still provide valid *player* data — which is the whole point of a roster-independent design — but their team-level records should not be inherited by anyone.

Also normalise venue names (the same ground appears under several spellings across seasons) and player names (initials vs full names, spelling variants). Build both as explicit, version-controlled mapping files, not inline string hacks. Log every unmapped name rather than silently dropping it.

### Rule-era flags
The game has changed. Encode the era as features and, where a rule invalidates old data, say so:
- **Impact Player** substitution (from IPL 2023) — effectively a 12th player. Squads passed to the predictor should accept up to 12 with an impact-player flag.
- Free hit rules, DRS introduction, and any powerplay/fielding-restriction changes.
- COVID-era neutral venues (2020 UAE, 2021 partial) — home advantage does not apply; flag these matches.
- Two-innings-per-side changes, if any occur before 2027.

---

## 4. REPOSITORY STRUCTURE

Create exactly this. Keep it clean; you will be living in it for many iterations.

```
ipl-predictor/
  data/
    raw/                  # downloaded, never edited
    interim/              # parsed, normalised parquet
    processed/            # feature tables
    LOCKBOX/              # sealed; see R2
  src/
    ingest.py             # raw -> interim, with alias/venue/name normalisation
    ratings.py            # as-of-date player rating engine
    features.py           # ball-state -> feature vector (SINGLE source of truth)
    ball_model.py         # multiclass outcome model
    simulator.py          # Monte Carlo innings/match simulator
    match_model.py        # baseline direct classifier (comparison only)
    evaluate.py           # THE HARNESS — see Section 7
    predict.py            # live CLI — see Section 9
    update.py             # post-match feedback ingestion — see Section 10
    calibrate.py          # probability calibration + drift monitoring
  tests/
    test_leakage.py       # R1 enforcement
    test_simulator.py     # simulator invariants
    test_determinism.py   # R6 enforcement
    test_features.py
  experiments/
    LEDGER.md             # append-only experiment log — see Section 8
    champion/             # current best model artifacts
    runs/                 # per-iteration outputs, keyed by run id
  configs/
    base.yaml             # all hyperparameters and switches live here
  Makefile
  README.md
```

`make eval` must run the full harness end to end and print the scorecard. `make test` runs all tests. Both must work from a clean checkout.

---

## 5. THE BALL-OUTCOME MODEL

### State representation
At every delivery, the state includes at minimum:

**Match context:** innings (1 or 2), over, ball-in-over, balls remaining in innings, wickets fallen, current score, venue, season, day/night flag, neutral-venue flag.

**Chase context (innings 2 only):** target, runs required, balls remaining, required run rate, difference between required RR and current RR. These are enormously predictive and are the main reason innings 2 is a different regime — consider whether to train separate models per innings or use innings as a feature with interactions. Test both.

**Batter:** identity-derived ratings (below), balls faced *this innings* (a set batter is a different player from a new one — this "settling" effect is real and large), runs scored this innings, batting hand, position in order.

**Bowler:** ratings, balls bowled this innings, overs remaining in his quota (max 4), bowling type, bowling hand.

**Matchup:** batter-hand vs bowler-type (left-hander vs off-spin, etc.), and direct batter-vs-bowler history where sample size permits — shrink hard, most pairs have almost no data.

**Phase:** powerplay (overs 0–5), middle (6–14), death (15–19). Behaviour differs sharply across phases; the model needs this explicitly even if it could in principle infer it from the over number.

**Partnership:** runs and balls in the current partnership.

### Player ratings — the cold-start requirement
This is the most important design constraint, because in 2027 there will be uncapped debutants with zero IPL balls.

Compute all player rates with **Bayesian shrinkage toward the league mean**:

```
rating = (observed_total + prior_strength * league_mean) / (observed_count + prior_strength)
```

A player with no history returns exactly league average. A player with 2000 balls returns essentially his true rate. No special-casing, no divide-by-zero, no garbage from a single lucky over. Tune `prior_strength` as a hyperparameter in the loop.

Apply **recency decay** — weight recent seasons more. Exponential decay per season, decay rate is a tunable hyperparameter. Career-long flat averages are wrong; a 2015 season should not count equally with 2026.

Compute ratings **per phase** (powerplay strike rate is a different skill from death strike rate) and, where sample size allows, **per venue** and **per bowling type faced**. Shrink each level toward the level above it (venue-specific → overall → league) — this is hierarchical shrinkage and it matters.

For genuinely new players, support an optional **prior injection** from external sources: domestic T20 (SMAT), other franchise leagues (BBL, CPL, SA20, ILT20), or U19 records. Build the hook now even if you populate it manually later. Document the mapping from external league to IPL-equivalent, and treat the conversion factor as a tunable parameter.

### Model class
Start with **multinomial logistic regression** as the baseline. Then try **gradient boosting** (LightGBM/XGBoost with `objective=multiclass`). Then consider a small neural net with player embeddings if and only if boosting has plateaued — embeddings are appealing but need a lot of data per player and will overfit the stars while learning nothing about the fringe players you actually need help with.

Whatever you use, it must output **calibrated probabilities**. Check calibration explicitly (reliability diagrams, per-class). Apply isotonic or Platt calibration on a held-out slice if raw outputs are miscalibrated. A ball model that is 3% miscalibrated compounds catastrophically over 240 simulated deliveries.

---

## 6. THE SIMULATOR

The simulator turns ball predictions into match predictions. It must faithfully reproduce T20 mechanics:

- **Strike rotation** on odd runs and at over end.
- **Wicket → next batter in**, following the given batting order; innings ends at 10 wickets.
- **Bowler rotation** respecting the 4-over quota and the no-consecutive-overs rule. You need a bowler-selection policy: learn the empirical policy from history (which bowler bowls which over, conditional on phase and match state) rather than hard-coding it. Note this policy is itself a model and can be improved in the loop.
- **Extras**: wides and no-balls do not consume a legal ball; no-balls give a free hit.
- **Innings end conditions**: 20 overs, 10 wickets, or target reached.
- **Super over** for ties — implement it, it decides real matches.
- **Impact Player** substitution, per current rules.
- **DLS** for rain-affected matches (at minimum, flag and exclude from training; ideally implement).

### Simulator invariants to test
Write these as actual tests, not vibes:
- Simulated distributions of final scores, wickets, and outcome frequencies must match historical empirical distributions for the same match states. Compare with a Kolmogorov–Smirnov test or a histogram overlay per phase.
- Mean simulated first-innings score at a given venue must match that venue's historical mean within noise.
- Win probability at the first ball of a match must be reasonably near 50% for evenly-matched sides, and must converge to 0 or 1 as the match resolves.
- Feeding the simulator the *actual* completed match state at each ball should produce a win-probability curve that ends at the correct result.

---

## 7. THE EVALUATION HARNESS

This is the centre of the project. Build it before you optimise anything.

### Splits
```
TRAIN       : first season .. (last season - 3)
VALIDATION  : last season - 2                  <- the loop optimises against this
LOCKBOX     : final 2 seasons                  <- SEALED until Phase 6
```

Additionally implement **walk-forward backtesting**: for each season S in a range, train on everything before S, evaluate on S. This is the closest simulation of how you will actually use the system and it exposes instability that a single split hides.

### Metrics — ball model
- Multiclass **log loss** (primary)
- Per-class log loss and Brier score, especially for `wicket`, `4`, `6` (the rare, high-impact classes)
- Calibration error (ECE) with reliability diagrams
- Accuracy is nearly meaningless here (predicting "1 run" always gets decent accuracy) — report it, but never optimise it

### Metrics — match model
- **Log loss** (primary) and **Brier score**
- Accuracy (report only)
- Calibration curve
- **Log loss as a function of match progress** — bucket by balls remaining. A good system should get monotonically more confident. If it does not, something is wrong.

### Mandatory baselines — every result is reported against these
1. **Coin flip** — 0.693 log loss, 0.25 Brier. Anything worse is broken.
2. **Toss-winner-always-wins** — the trivial predictor.
3. **Historical base rates** — for the ball model, the marginal outcome distribution; conditioned on phase for a stronger version.
4. **Team-name-only logistic regression** — the naive model everyone builds. Your roster-based system must beat it, or the entire premise is unjustified.
5. **Previous champion** — the current best in `experiments/champion/`.

A new model that does not beat all five is not an improvement.

### Reality check — expected metric ranges
Internalise these. They are how you detect that you have fooled yourself.

| Metric | Expected | Red flag |
|---|---|---|
| Pre-match win accuracy | 58–65% | **>70% means you have a leak** |
| Pre-match log loss | 0.62–0.67 | <0.55 means you have a leak |
| Ball-outcome log loss | modest gain over phase-conditional base rate | large gain means you have a leak |
| Mid-innings win accuracy | 70–85% | fine — the match state legitimately carries this |

T20 cricket is genuinely high-variance. Betting markets, with vastly more information than you have, sit around 60% pre-match. **If your pre-match accuracy exceeds 70%, stop everything and hunt the leak.** The usual culprits: a feature computed over the full dataset, first-innings totals used to predict first-innings events, "player of the match", final scores in the feature table, or a shuffled split.

### The leakage test (`tests/test_leakage.py`)
Automate it. Take a match M. Compute its feature vector. Then corrupt every record dated after M (shuffle labels, randomise values) and recompute the feature vector. **The vectors must be byte-identical.** If any feature changes, that feature depends on the future. Run this on a random sample of matches every single iteration.

---

## 8. THE IMPROVEMENT LOOP

This is the harness engineering. Once Phases 0–2 are done, you run this loop autonomously.

### Protocol — repeat until a stopping condition fires

```
1. READ  experiments/LEDGER.md in full. Do not repeat a failed experiment.
2. HYPOTHESISE. Write down ONE change and, BEFORE running it, a prediction:
     - what you expect to change, in which direction, by roughly how much
     - why, mechanistically
   A hypothesis without a mechanism is a guess; log it as such.
3. IMPLEMENT on a branch. One change only (R7).
4. TEST. Run `make test` including the leakage test. If any test fails, the
   iteration is void — fix and restart.
5. EVALUATE. Run `make eval` with the fixed seed on VALIDATION only.
6. QUANTIFY THE NOISE. Bootstrap the metric difference vs champion
   (>=1000 resamples over matches). Get a 95% CI on the difference.
7. DECIDE:
     - CI excludes zero and favours the challenger -> ACCEPT, promote to champion
     - otherwise                                   -> REJECT
   No exceptions. Not "it's directionally better." Not "it should help."
8. LOG to LEDGER.md regardless of outcome. Failed experiments are the most
   valuable entries in the file.
9. Every 5 iterations: re-read Section 2 and re-run the full test suite.
```

### Ledger format (append-only)
```markdown
## Run 0042 — 2026-09-02T14:31Z
**Hypothesis:** Adding balls-faced-this-innings for the batter should reduce
ball log loss, because a set batter scores materially faster than a new one and
the model currently cannot distinguish them.
**Predicted:** ball log loss -0.005 to -0.015.
**Change:** src/features.py — added `batter_balls_this_innings`, `batter_runs_this_innings`.
**Result:** ball logloss 1.4021 -> 1.3894 (delta -0.0127, 95% CI [-0.0168, -0.0089])
           match logloss 0.6612 -> 0.6588 (delta -0.0024, 95% CI [-0.0071, +0.0023])
**Decision:** ACCEPT (ball CI excludes zero; match effect not significant, noted)
**Notes:** Effect concentrated in overs 6-14, as expected. Death overs unaffected —
worth investigating whether the settling effect saturates.
```

### Idea backlog — work through these, roughly in this order
Cheap and high-value first:

1. Batter settling (balls faced this innings)
2. Phase-specific player ratings
3. Required-run-rate pressure features for innings 2
4. Bowler quota-remaining and over-in-spell
5. Batter-hand vs bowler-type matchups
6. Venue par score and venue-specific scoring rates
7. Recency decay rate tuning
8. Shrinkage prior strength tuning
9. Separate models per innings vs pooled with interactions
10. Gradient boosting to replace logistic regression
11. Learned bowler-selection policy for the simulator
12. Hierarchical shrinkage (venue → overall → league)
13. Partnership state features
14. Toss and bat/field decision interactions with venue
15. Rest days / travel / short turnarounds
16. Dew proxy (night match at a known dew-affected venue, second innings)
17. Player age curves
18. Player embeddings (last — high overfit risk)

### Stopping conditions
Stop when **any** of these fires:
- 15 consecutive rejected experiments
- Total validation evaluations reach 200 (beyond this you are overfitting the validation set no matter how careful you are)
- Wall-clock budget exhausted
- Validation improves while walk-forward backtest degrades — a clear overfitting signal; stop, revert to the last run where both moved together

**Announce which condition fired.** Then proceed to Phase 6.

### How not to fool yourself
- If a change produces a suspiciously large gain, your first hypothesis is a bug, not a breakthrough. Investigate before accepting.
- Track the number of validation evaluations. Report it in the final writeup. It is the multiple-comparisons denominator on everything you claim.
- Periodically re-run an *accepted* change in isolation against the original baseline. Accepted changes sometimes stop helping once other changes land.
- Never delete a ledger entry.

---

## 9. THE LIVE PREDICTION INTERFACE

This is what I will actually use in 2027. It must be dead simple.

### Input — a JSON fixture file
```json
{
  "date": "2027-04-12",
  "venue": "M. A. Chidambaram Stadium",
  "team_a": "Chennai Super Kings",
  "team_b": "Mumbai Indians",
  "xi_a": ["Player One", "...eleven names..."],
  "xi_b": ["...eleven names..."],
  "impact_a": "Optional Twelfth Name",
  "impact_b": "Optional Twelfth Name",
  "batting_order_a": ["...optional, defaults to XI order..."],
  "toss_winner": "Chennai Super Kings",
  "toss_decision": "field",
  "live_state": null
}
```

Where `live_state`, when present, is:
```json
{
  "innings": 2, "over": 14, "ball": 3,
  "score": 118, "wickets": 4, "target": 187,
  "striker": "Name", "non_striker": "Name", "bowler": "Name",
  "striker_balls_faced": 22, "striker_runs": 31
}
```

### Output
```
MATCH PREDICTION
  Chennai Super Kings   62.4%   [58.1 - 66.7]   <- simulation CI
  Mumbai Indians        37.6%

PROJECTED SCORE (innings 1)
  median 178   |   80% interval [151 - 206]

NEXT BALL
  0 runs   38.2%      4 runs   11.4%
  1 run    34.1%      6 runs    5.8%
  2 runs    5.9%      wicket    3.9%
  3 runs    0.4%      extra     2.3%

CONFIDENCE
  21/22 players have IPL history (>=100 balls)
  1 player (Name) has no IPL record -> treated as league average
  Model calibration on last 50 matches: within tolerance
  Pre-match predictions are ~60-64% accurate. This is a probability, not a forecast.
```

Every output must carry an **uncertainty statement**. If several players are unknown, say so loudly. If the model is drifting out of calibration, say so. The most dangerous version of this system is one that sounds certain.

Also expose:
- `--simulate-full` : full ball-by-ball simulated commentary of one sampled match
- `--win-prob-curve` : win probability over the course of a completed match
- `--explain` : the top contributing features to the current prediction

---

## 10. THE FEEDBACK LOOP (post-match learning)

After a real 2027 match, I feed the actual data back and the system gets better. Build `src/update.py` for this.

### Ingestion
Accept a completed match in Cricsheet JSON format, or a CSV of deliveries in the project's canonical schema. Validate it hard: reject malformed input rather than silently corrupting the training set. Append to `data/raw/` and re-run ingest.

### What updating means
Support two modes:
- `--mode refresh` (default) — recompute player ratings and team context including the new match, keep the existing trained model. Fast, run after every match.
- `--mode retrain` — full retrain. Slow, run weekly or after ~20 new matches.

Recomputing ratings after every match is the highest-value, cheapest update, because the ratings carry most of the roster-specific signal.

### Prediction logging — do this from day one
Before each match, log the prediction to `experiments/predictions.jsonl`. After the match, log the actual outcome. This gives you a genuine out-of-sample track record, which is worth more than any backtest.

Build `make scorecard` to report, over the logged predictions:
- running log loss and Brier score
- calibration curve (predicted 60% buckets should win ~60% of the time)
- comparison against the baselines from Section 7
- ball-level log loss where ball-by-ball data was logged live

### Drift detection
Fire a warning when:
- rolling 20-match log loss exceeds the validation log loss by more than the bootstrap CI
- calibration error exceeds a threshold
- an unusual number of unknown players is appearing (roster churn the ratings have not caught up with)

Drift after an auction is expected and normal. Say so in the warning rather than treating it as a failure.

---

## 11. PHASES

Work through these in order. Report at each gate and wait for my go-ahead before proceeding.

- **Phase 0 — Scaffold.** Repo structure, Makefile, configs, empty modules, `make test` passing on stubs. Confirm the environment (Python version, available libraries).
- **Phase 1 — Data.** Ingest Cricsheet, build alias/venue/name maps, produce clean interim parquet. Report: matches parsed, date range, unmapped names, anomalies found. Seal the lockbox.
- **Phase 2 — Harness first.** Build `evaluate.py`, all five baselines, the leakage test, the bootstrap machinery, the ledger. **Report baseline numbers before any real model exists.** This is the gate that makes everything after it trustworthy.
- **Phase 3 — Minimum viable model.** Ratings engine + logistic ball model + simulator. Get an honest end-to-end number. Expect it to be mediocre. Do not tune yet.
- **Phase 4 — The loop.** Run Section 8 autonomously. Report a summary every 10 iterations: accepted, rejected, current champion metrics, ledger highlights.
- **Phase 5 — Interface.** `predict.py`, `update.py`, `make scorecard`, documentation.
- **Phase 6 — Lockbox.** One evaluation on the sealed data. Report the numbers whatever they are. If lockbox performance is materially worse than validation, the gap is your true overfitting penalty — quantify it and say so plainly.

---

## 12. FINAL DELIVERABLES

1. Working repo, `make test` and `make eval` green from clean checkout
2. `experiments/LEDGER.md` — the complete experiment history including failures
3. `README.md` — how to predict a match in three commands
4. **`FINDINGS.md`** — an honest writeup containing:
   - final lockbox metrics vs all five baselines
   - number of validation evaluations performed (the multiple-comparisons denominator)
   - the validation-to-lockbox gap, stated plainly
   - what actually helped, ranked by effect size
   - what surprisingly did not help
   - **known limitations**: what the model is blind to (injuries revealed at toss, dew, pitch preparation, impact-player tactics, player form outside the IPL, captaincy, an entirely new team's dynamics)
   - honest guidance on how much to trust a given prediction

---

## 13. HOW TO TALK TO ME

- Show me numbers, not adjectives. "Log loss 0.641, down 0.008, CI excludes zero" not "significantly improved."
- When you hit an ambiguity that materially changes the design, ask. Do not guess and proceed.
- When something surprises you, say so before rationalising it.
- If you think a part of this prompt is wrong or will not work, tell me. It is a specification, not scripture — but argue the case, do not silently deviate.
- I would rather have an honest 61% than a fake 85%. Optimise accordingly.

---

**Begin with Phase 0. Confirm your environment, create the scaffold, and report before proceeding to Phase 1.**
