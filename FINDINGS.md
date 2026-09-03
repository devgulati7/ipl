# FINDINGS — Self-Improving IPL Prediction System

Honest writeup, per spec §12. Numbers not adjectives.

---

## 1. Headline

A roster-based IPL predictor: one multiclass next-ball model (multinomial
logistic over 24 features), match win probability by Monte Carlo simulation of
that model (never a separate classifier).

**The ball model generalises. The pre-match win model does not beat a coin flip.**
The lockbox (final two seasons, 2025–26, 144 matches, 34,798 deliveries)
confirmed both, cleanly:

| metric | VALIDATION 2024 | LOCKBOX 2025–26 | gap | best baseline (lockbox) |
|---|---|---|---|---|
| ball-outcome log loss | 1.6314 | **1.6329** | +0.0015 | 1.6567 phase-conditional |
| pre-match win log loss | 0.7003 | **0.7059** | +0.0056 | 0.6851 historical base rate |
| pre-match win accuracy | 0.507 | **0.500** | −0.007 | 0.569 historical base rate |
| pre-match win Brier | 0.2536 | **0.2553** | +0.0017 | 0.2460 historical base rate |

**Ball model, lockbox:** −0.0238 log loss vs the phase-conditional base rate,
95% CI [−0.0270, −0.0208] — excludes zero. The margin is *the same* as on
validation (−0.0219). Per-class calibration is excellent (wicket ECE 0.0009,
six ECE 0.018). The 24 validation evaluations did not overfit it.

**Match model, lockbox:** log loss 0.7059 vs coin flip 0.6931 — **+0.0128, 95%
CI [−0.0049, +0.0385], does not beat the coin flip.** It is 4th of 5 baselines,
ahead only of the badly-calibrated team-name logistic. The trivial
"bat-first team wins ~57%" predictor (`historical_base_rate`) beats the entire
simulation by 0.021 log loss and 7 points of accuracy.

This is the outcome the spec asked for: "I would rather have an honest 61% than a
fake 85%." The pre-match number here is an honest ~50%.

## 2. Multiple-comparisons denominator and the validation→lockbox gap

**24 validation evaluations** were performed across Phases 2–4 (harness baselines,
MVP, 16 loop iterations, walk-forward checks). Every "significant" claim should be
read against that denominator. The three accepted changes were each re-verified
on a full 5-season walk-forward and held up on every season.

**The gap, stated plainly:**
- Ball model: **+0.0015 log loss** validation→lockbox. Negligible. The
  improvement over baseline is if anything slightly *larger* out of sample
  (−0.0238 vs −0.0219). No overfitting penalty — the walk-forward already
  predicted this.
- Match model: **+0.0056 log loss** validation→lockbox. Small in absolute terms,
  but the model was already at the coin-flip line on validation, so out of
  sample it lands clearly on the wrong side of it. The true overfitting penalty
  on the match model is modest; the problem is not overfitting, it is that there
  was never a real edge to overfit.

## 3. What actually helped (ranked by effect size)

| change | ball log loss delta (VAL) | 5-season walk-forward mean delta |
|---|---|---|
| batter settling — balls faced this innings + a "settled" flag | −0.0028 | part of −0.0042 |
| bowler workload — balls bowled this innings, overs left in quota | −0.0008 | " |
| shrinkage prior 200 → 100 balls (less shrinkage) | −0.0002 | " |
| **combined champion vs MVP** | **−0.0038** | **−0.0042 (every season)** |

The as-of-season Bayesian-shrunk per-phase player ratings are the backbone — they
alone take the ball model from a 1.68 marginal baseline to 1.65 phase-conditional
to 1.63. The loop's feature additions are real but small.

## 4. What surprisingly did NOT help

- **Gradient boosting (LightGBM).** Point estimate marginally better (1.6308) but
  the bootstrap CI was huge and it made the rare classes (wicket, 6) *worse* and
  less calibrated. The signal in these features is close to linear; a flexible
  model just fits noise.
- **Learned bowler-selection policy.** The clearest mechanistic idea in the
  backlog — match death bowlers to death overs. Single-season it looked great
  (+5pp match accuracy). On a 218-match walk-forward the gain vanished (accuracy
  −1pp, calibration worse). The single-season result was noise.
- **Venue par score, partnership state, RRR non-linearities, home-advantage as a
  per-ball feature, separate innings-1/innings-2 models, recency half-life
  tuning.** All directionally plausible, none beat the bootstrap CI.
- The through-2023 model could not anticipate 2024's scoring surge (sim median
  1st-innings 163 vs actual 190) — not a bug, a genuine regime shift.

## 5. The data-resolution wall, and why the simulator lost to a base rate

**T20 match outcomes are variance-dominated to the point that simulator
refinements cannot be distinguished from noise on the available data.** The
bootstrap 95% CI on match log loss is ≈ ±0.02 at 144 matches, ±0.006–0.010 at
200+; plausible mechanical improvements are −0.002 to −0.005. The loop stopped
not because ideas ran out but because the evaluation could no longer resolve
them.

The lockbox made this concrete. `historical_base_rate` — "the team batting first
wins P% of the time", P learned from history, applied via the toss — scored
**0.685 log loss / 56.9% accuracy** on 2025–26. The full roster-based simulation
scored **0.706 / 50.0%**. Simulating 144 matches ball-by-ball, 10,000 times each,
lost to one number. Reasons, in order of likely impact:

1. **Compounding.** A ball model that is 1–2% miscalibrated on the rare classes
   (wicket, 6) drifts over 240 simulated deliveries; the innings-total
   distribution ends up too narrow and too anchored to the training mean, which
   compresses the gap between teams to almost nothing (pre-match P(win) rarely
   leaves 0.45–0.55).
2. **MVP simulator mechanics** (§6) — naive bowler policy, wicket = 0 runs, no
   free hit, coin-flip ties — each shaves a little discriminative power.
3. **The base rate is genuinely strong in this era.** Batting first has been
   worth ~57% in recent IPL; a predictor that knows only the toss is already
   near the ceiling. The simulator has to *earn back* that signal from player
   ratings and mostly fails to.

More seasons of data raise the ceiling. A better-calibrated ball model and a
non-MVP simulator would help. Cleverer match-level modelling on the current data
would not — there is too little signal to fit.

## 6. Known limitations — what the model is blind to

- **Team news revealed at the toss** — a star rested or injured. The XI is taken
  as given; last-minute changes are not modelled.
- **Dew.** Flagged as a venue/season attribute hook but never populated; the
  second-innings dew advantage at night games is not in the model.
- **Pitch preparation / specific surface** on the day — only a venue-level
  as-of scoring rate, and that feature was rejected by the loop anyway.
- **Impact Player tactics.** The 12th player is accepted into the XI list but the
  substitution timing and its tactical use are not simulated.
- **Player form outside the IPL** (SMAT, BBL, SA20, U19). The external-prior hook
  exists in `configs/base.yaml` and `ratings.py` but is unpopulated — an uncapped
  2027 debutant is treated as exactly league-average.
- **Batting hand, bowling type, age.** Not in Cricsheet; `people.parquet` carries
  null columns and an ESPNcricinfo id bridge for a future scrape. So no
  left/right matchup features, no age curves.
- **Captaincy, team dynamics, an entirely new franchise**, travel/rest between
  matches, in-match momentum beyond partnership runs.
- **The simulator's MVP mechanics:** wicket ball scores 0 (no run-out-plus-run,
  no byes/leg-byes channel), no free-hit effect, ties resolved by a fair coin
  rather than a simulated Super Over, DLS flag-only.

## 7. How much to trust a given prediction

- **Pre-match: do not use the simulator's number. Use the base rate.** On the
  lockbox the roster simulation was no better than a coin flip and worse than
  "bat-first team wins ~57%". If you want a pre-match lean, take the team the
  toss puts in first and give them ~55–57%. The simulator's pre-match output is
  currently for consistency with the in-play model, not for standalone use.
  If the CONFIDENCE block flags ≥3 unknown players, trust nothing here.
- **In-play:** the win probability updates every ball and becomes genuinely
  informative deep into a chase (the match state legitimately carries the
  signal). A mid-death-overs win probability is worth more than any pre-match
  number.
- **Next-ball distribution:** well-calibrated on the common outcomes (0, 1, 4);
  the rare high-impact classes (wicket, 6) are calibrated to within ~1–2% but
  compound over a simulated innings, which is part of why the match model is only
  as good as it is.
- **Projected score:** the median is anchored to the training distribution. In a
  season that is scoring unusually high or low, expect the projection to lag
  reality by 1–2 weeks until ratings catch up (run `update --mode refresh` after
  each match).

## 8. Reproduce

```
python make.py ingest        # rebuilds data/interim + seals the lockbox
python make.py test          # 63 tests incl. the leakage + determinism gates
python make.py eval          # baselines + champion on VALIDATION 2024
python -m src.predict fixtures/example.json
```

All numbers are seeded (R6) and byte-reproducible. The complete experiment
history, including every rejected change, is in `experiments/LEDGER.md`.
