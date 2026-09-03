# Experiment Ledger — append-only

Rules (spec 8): one change per iteration (R7); a change is ACCEPTED only if the
bootstrap 95% CI of the metric difference vs champion excludes zero and favours
the challenger (R4); failed experiments stay in the file forever; never delete an
entry.

Format:

```
## Run NNNN — <ISO8601 UTC>
**Hypothesis:** <one change> + <mechanism>
**Predicted:** <metric, direction, rough magnitude> BEFORE running
**Change:** <files touched, one change only>
**Result:** <metric before -> after (delta, 95% CI)> for each reported metric
**Decision:** ACCEPT | REJECT (+ reason tied to the CI)
**Notes:** <where the effect concentrated, surprises, follow-ups>
```

Validation-evaluation counter (multiple-comparisons denominator, spec 8): **24**

---

## Phase 4 — improvement loop, batch 2 (Runs 0013–0016), 2026-09-03

Focus: the simulator / match model (ball model plateaued in batch 1). Champion
unchanged — **v3, ball log loss 1.6314**.

| Run | Change (one) | eval | result | Decision |
|---|---|---|---|---|
| 0013 | learned bowler-selection policy (#11): per-bowler over-usage profile from history, greedy phase-aware schedule vs round-robin | match, VAL 2024 (71) | ll 0.7003→0.6960, acc 0.507→0.563, Δ−0.0043 CI [−0.0102, +0.0015] | REJECT |
| 0013b | same, 3-season walk-forward (2022–24, 218 matches) — larger sample | match | ll 0.6951→0.6929, acc 0.514→0.500, Δ−0.0022 CI [−0.0078, +0.0030] | REJECT |
| 0014 | separate innings-1 / innings-2 ball models (#9) | ball, VAL | 1.6314→1.6315, Δ+0.0002 CI [−0.0006, +0.0010] | REJECT |
| 0015 | recency half-life 3 → 2 / 4 / 5 (#7) | ball, VAL | 2.0 worse (sig); 4.0/5.0 Δ≈−0.00007 CI spans 0 | REJECT (keep 3) |
| 0016 | `home_effect` per-ball feature: batting side home/away/neutral | ball, VAL | 1.6314→1.6314, Δ+0.00006 | REJECT |

**Predicted vs actual:** the learned bowler policy was the batch's best bet —
predicted a clear match-model gain from matching death bowlers to death overs.
Point estimate moved the right way (acc +5pp single-season) but **evaporated on
the 3-season set** (acc −1pp, ECE worse) and never cleared the bootstrap CI. The
single-season accuracy jump was noise.

**Key finding — the data resolution wall.** Every simulator refinement (bowler
policy, innings split) lands *inside* the match-outcome noise band even at 218
matches. T20 results are high-variance enough that the bootstrap CI on match log
loss is ≈ ±0.006–0.010, and plausible mechanical improvements are −0.002 to
−0.005. This is the same wall the spec cites (betting markets ~60% pre-match).
The simulator sits at **~0.695 log loss / ~51–56% accuracy** — a weak but real
signal that cannot be pushed further with the validation data available.

**STOPPING CONDITION ANNOUNCED (spec §8).** Two conditions in view:
(1) ~12 consecutive rejected experiments since the last accept (Run 0006), close
to the 15-reject limit; (2) more fundamentally, match-model improvements are
below the resolution of the available data — further iteration would be
overfitting the validation set (spec: "beyond this you are overfitting the
validation set no matter how careful you are"). Ball model independently
plateaued. **Ending the loop at champion v3.** Proceeding to Phase 5, then the
one-shot lockbox evaluation (Phase 6).

**Overfitting check (spec §8 stopping condition) — PASSED.** The 3 accepted ball
features + prior_strength were re-run on a full walk-forward (train `< S`, eval
`S`) for S = 2020..2024:

| season | v0 ball ll | v3 ball ll | delta |
|---|---|---|---|
| 2020 | 1.5542 | 1.5497 | −0.0045 |
| 2021 | 1.5521 | 1.5476 | −0.0045 |
| 2022 | 1.5869 | 1.5830 | −0.0040 |
| 2023 | 1.5966 | 1.5926 | −0.0040 |
| 2024 | 1.6352 | 1.6314 | −0.0038 |
| mean | 1.5850 | 1.5808 | **−0.0042** |

The champion beats v0 on *every* season by a consistent margin. Validation and
walk-forward move together — no overfitting signal. (Ball log loss is lower in
2020–21 and rises through 2024: later seasons are genuinely higher-variance,
not a model regression.)

**Champion v3 — final loop state:**
- flags: batter_settling, bowler_workload  | prior_strength 100 | half-life 3
  | logistic, pooled | bowler policy: heuristic (empirical not accepted)
- ball log loss (VAL 2024): **1.6314** vs 1.6533 phase-conditional baseline,
  Δ−0.0219 CI [−0.0282, −0.0166]
- match log loss (VAL 2024, 2000 sims): **0.7003**, accuracy 0.507, ECE 0.020

Total validation evaluations across Phases 2–4: **24** (the multiple-comparisons
denominator for every headline number).

---

## Run 0018 — 2026-09-03 (Phase 6: LOCKBOX — BURNED, one evaluation, R2)

The single permitted evaluation on the sealed final two seasons. Champion v3
trained on all open data (2008–2024); scored on 2025–26 (144 matches after
dropping no-results, 34,798 deliveries). `experiments/champion/LOCKBOX_RESULT.json`.

**BALL MODEL — lockbox:**
| | lockbox | validation 2024 | gap |
|---|---|---|---|
| log loss | 1.6329 | 1.6314 | +0.0015 |
| Brier | 0.7464 | 0.7461 | +0.0003 |
| ll(wicket) / ECE | 0.1961 / 0.0009 | 0.2008 / 0.002 | — |
| ll(6) / ECE | 0.2742 / 0.018 | 0.2575 / 0.018 | — |

vs phase-conditional base rate (lockbox 1.6567): **Δ −0.0238, 95% CI
[−0.0270, −0.0208], excludes zero.** Same margin as validation (−0.0219).
**No overfitting penalty. The ball model generalises.**

**MATCH MODEL — lockbox (10,000 sims/match):**
| model | log loss | Brier | accuracy | ECE |
|---|---|---|---|---|
| historical_base_rate (bat-first) | **0.6851** | 0.2460 | **0.569** | 0.028 |
| toss_winner_wins | 0.6914 | 0.2492 | 0.556 | 0.064 |
| coin_flip | 0.6931 | 0.2500 | 0.431 | 0.069 |
| **champion simulator** | **0.7059** | 0.2553 | **0.500** | 0.080 |
| team_name_only_logreg | 0.7185 | 0.2623 | 0.514 | 0.134 |

vs coin flip: Δ +0.0128, 95% CI [−0.0049, +0.0385] — **does not beat it.**
Validation→lockbox gap +0.0056. The simulator is 4th of 5, beaten by the trivial
bat-first base rate by 0.021 log loss / 7 pts accuracy.

**Verdict (honest, per R5 and spec §13):** the ball model is a real, calibrated,
generalising improvement over base rates. The pre-match win simulator has **no
edge** — it is a coin flip out of sample and loses to a one-number base rate.
This is the correct, un-fooled result. Full analysis in `FINDINGS.md`.

**Lockbox status: BURNED.** No further evaluation against 2025–26 is permitted.

---

## Run 0017 — 2026-09-03 (Phase 5: interface)
**Change:** implemented `predict.py` (fixture JSON → match prob + CI, projected
score, next-ball distribution, mandatory confidence/uncertainty block, `--explain`,
`--log`), `update.py` (hard match validation, `--mode refresh|retrain`,
prediction logging to `experiments/predictions.jsonl`, `--record-outcome`,
`make scorecard`), `calibrate.drift_report` (rolling log loss / ECE / roster-churn
warnings, post-auction drift noted as expected). Live model trains on all
non-lockbox data, cached at `experiments/champion/live_model.pkl`.
**Result:** 63 tests pass. `predict fixtures/example.json` produces the spec §9
report; a 2-unknown-player fixture flags both by name.
**Decision:** n/a (interface phase — no metric change).
**Notes:** `--simulate-full` and `--win-prob-curve` are stubs pointing at the
mechanism (the vectorised engine returns distributions, not one commentary line);
full single-match narration deferred.

---

## Phase 4 — improvement loop, batch 1 (Runs 0004–0012), 2026-09-02

Primary metric: **ball-model multiclass log loss on VALIDATION 2024**. A change is
ACCEPTed only if the whole-match bootstrap 95% CI of the difference vs the
current champion excludes zero and favours the challenger (R4). One flag per
iteration (R7). Champion predictions cached in `experiments/champion/`.

Champion track: v0 **1.6352** → v1 1.6324 → v2 1.6316 → **v3 1.6314**.

| Run | Change (one) | ball ll | Δ vs champ | 95% CI | Decision |
|---|---|---|---|---|---|
| 0004 | +`batter_settling` (idea #1): batter_balls_faced this innings + settled flag | 1.6324 | −0.00282 | [−0.00407, −0.00155] | **ACCEPT → v1** |
| 0005 | +`bowler_workload` (idea #4): balls bowled this innings + overs left | 1.6316 | −0.00081 | [−0.00148, −0.00028] | **ACCEPT → v2** |
| 0006 | `prior_strength` 200 → 100 (idea #8) | 1.6314 | −0.00022 | [−0.00036, −0.00008] | **ACCEPT → v3** |
| 0007 | +`venue_par` (idea #6): as-of venue runs/ball | 1.6311 | −0.00044 | [−0.00103, +0.00016] | REJECT (CI spans 0) |
| 0008 | +`partnership` (idea #13): partnership runs & balls | 1.6312 | −0.00040 | [−0.00090, +0.00010] | REJECT |
| 0009 | +`rrr_nonlinear` (idea #3): rrr², wkts-in-hand, interaction | 1.6316 | +0.00003 | [−0.00042, +0.00050] | REJECT |
| 0010 | `prior_strength` 200 → 400 | 1.6319 | +0.00032 | [+0.00021, +0.00044] | REJECT (worse, sig) |
| 0011 | `recency_halflife` 3 → 2 / 3 → 5 | — | — | — | inconclusive (run interrupted; re-do) |
| 0012 | ball model `logistic` → `gbm` (LightGBM, idea #10) | 1.6308 | −0.00062 | [−0.00539, +0.00447] | REJECT (CI huge; ll_wkt & ece_wkt *worse*) |

**Predicted vs actual:** batter_settling predicted −0.005…−0.015, got −0.0028
(smaller, still significant — the effect is real but the pooled logistic only
partly exploits it). GBM predicted a clear win from non-linear interactions; got
a noisier model that overfits the rare classes (wicket log loss 0.2008 → 0.2022)
and whose match-to-match variance swamps the mean gain.

**State of play after batch 1:**
- Ball model has plateaued: 1.6352 → 1.6314 (−0.0038 total), remaining candidate
  effects are < 0.001 and mostly not beating noise on 71 validation matches.
- Match model (simulator, 2000 sims, champion v3 features): log loss **0.7003**
  (was 0.7021), accuracy **0.507** (was 0.451), ECE 0.020. Still not significantly
  better than a coin flip (Δ +0.0072, CI [−0.0042, +0.0193]) but the direction and
  the accuracy jump are encouraging.
- No leak signals throughout — every gain is small, exactly as spec §7 predicts
  for leak-free work. Leakage test green every iteration.

**Next:** the lever is the simulator, not more scalar ball features —
learned bowler-selection policy (#11), separate innings-1/innings-2 ball models
(#9), and richer team-discriminating state. GBM parked (revisit with heavier
regularisation / more data at Phase 6-scale).

---

## Run 0003 — 2026-09-02 (Phase 3: minimum viable model)
**Change:** implemented `ratings.py` (as-of-season Bayesian-shrunk per-phase
player ratings), `features.py` (`assemble_features` shared assembler +
leakage-safe `build_table`), `ball_model.py` (standardised multinomial logistic
+ numpy fast path), `simulator.py` (vectorised Monte Carlo, N sims in lockstep).
Wired `evaluate_mvp` into the harness.

**Leak found and fixed by the leakage test:** league means were computed over
the *full* fitted dataset, so they moved when future matches were added. Now
computed as-of (seasons strictly before the query season). `tests/test_leakage.py`
now passes byte-identical under future corruption.

**End-to-end numbers — VALIDATION 2024, TRAIN 2008–2023, no tuning:**

BALL MODEL (MVP multinomial logistic, 20 features):
| metric | MVP | phase-conditional baseline | delta (95% CI) |
|---|---|---|---|
| log loss | **1.6352** | 1.6533 | −0.0181 [−0.0238, −0.0132] |
| Brier | 0.7471 | 0.7529 | — |
| ll(wicket) | 0.2009 | 0.2019 | — |
| ll(6) | 0.2589 | 0.2663 | — |

A *modest* significant gain over the phase-conditional base rate — exactly what
spec §7 says a leak-free ball model should look like.

MATCH MODEL (MVP simulator, 2000 sims/match, 71 matches):
| metric | MVP simulator | coin flip |
|---|---|---|
| log loss | 0.7021 | 0.6931 |
| Brier | 0.2545 | 0.2500 |
| accuracy | 0.451 | — |
| ECE | 0.070 | — |
vs coin flip: delta +0.0090, 95% CI [−0.0036, +0.0204] — **not significant; the
MVP does not yet beat a coin flip.**

**Decision:** n/a (MVP phase — no tuning). **This is the honest mediocre number
Phase 3 expects.**

**Why the match model is flat (diagnosed, not rationalised):**
- Simulated pre-match P(team_a wins) barely leaves 0.50 (only 4 / 71 matches
  outside [0.45, 0.55]). The 0.451 "accuracy" is threshold tie-break noise.
- Simulated median 1st-innings score = **163.1**; train 2008–2023 mean = **163.9**
  — the simulator reproduces its training distribution correctly. 2024 actually
  averaged **189.6** (2023 was already 183.5): a real scoring surge the
  through-2023 model cannot anticipate. Not a bug — a stated limitation.
- The phase-level rating features carry weak team discrimination. Adding venue
  par (idea #6), batter settling (#1), partnership state (#13), and a learned
  bowler policy (#11) is the loop's job.

**Simulator MVP simplifications (all to be revisited):** naive round-robin
bowler policy; wicket ball scores 0 (no run-out-plus-run, no byes/leg-byes
channel); no free-hit effect; no Impact Player; DLS flag-only; ties resolved by
a fair coin instead of a simulated Super Over.

---

## Run 0002 — 2026-09-02 (Phase 2: harness first)
**Change:** implemented `src/evaluate.py` end to end — chronological split
resolver, walk-forward backtest, 5 match baselines + 4 ball baselines, metric
bundles (log loss, Brier, per-class log loss for wicket/4/6, ECE), whole-match
bootstrap CI, ledger helpers. Fixed an R6 violation: `rng_from` used Python's
per-process-salted `hash()` — replaced with blake2b. Golden test added.

**Baseline numbers — VALIDATION = 2024 (71 matches) ; TRAIN = 2008–2023 (1019):**

MATCH MODEL — P(team_a wins), team_a = arbitrary Cricsheet list order:
| baseline | log loss | Brier | acc | ECE |
|---|---|---|---|---|
| coin_flip | 0.6931 | 0.2500 | 0.493 | 0.007 |
| toss_winner_wins | 0.6969 | 0.2519 | 0.437 | 0.077 |
| historical_base_rate (bat-first) | 0.6957 | 0.2513 | 0.507 | 0.037 |
| team_name_only_logreg (+home,+bat-first, C=0.25) | 0.7093 | 0.2578 | 0.493 | 0.097 |

Walk-forward (2016–2024), team_name_only_logreg vs coin_flip:
mean logloss **0.6933 vs 0.6931**, mean accuracy **0.540**. Per season the logreg
ranges 0.663–0.746 — no consistent edge over a coin flip.

BALL MODEL — 9-class next-ball outcome:
| baseline | log loss | Brier | ll(wkt) | ll(4) | ll(6) |
|---|---|---|---|---|---|
| uniform | 2.1972 | 0.8889 | 0.2251 | 0.3813 | 0.2699 |
| marginal_base_rate | 1.6806 | 0.7656 | 0.2033 | 0.3809 | 0.2677 |
| phase_conditional_base_rate | 1.6533 | 0.7529 | 0.2019 | 0.3754 | 0.2663 |

Bootstrap sanity: phase_conditional beats marginal by −0.0273 ball log loss,
95% CI [−0.0313, −0.0232] (excludes 0 — machinery works). team_name_only_logreg
vs coin_flip: +0.0161, 95% CI [−0.0291, +0.0588] (includes 0).

**Decision:** n/a (harness phase). **Bars the MVP must clear:** match log loss
< 0.693 with ECE in tolerance and accuracy ~58–65% (not >70 — leak); ball log
loss materially < 1.6533.
**Notes:** `toss_winner_wins` is the *calibrated* form (predict toss winner at
train P(toss winner wins) ≈ 0.5), not the literal "always" — the literal form is
just a clipped 0/1 and pollutes the log-loss scale without adding information.
`previous_champion` baseline is wired but inert until Phase 4. No leak signals:
every match baseline sits at coin-flip ± noise, exactly as spec 7 predicts.

---

## Run 0001 — 2026-09-02 (Phase 1: data)
**Change:** implemented `src/ingest.py`; built team/venue alias maps from all raw
spellings; parsed the full Cricsheet IPL archive.
**Result:** 1243 matches parsed, 2008-04-18..2026-05-31. Open set (<=2024):
1095 matches / 260,920 deliveries / 17 seasons / 732 players. Lockbox {2025,2026}:
148 matches, sealed to `data/LOCKBOX/` + `SEALED.txt` (R2). 0 unmapped teams,
0 unmapped venues, 0 parse anomalies. 12 run-margin mismatches vs recomputed
scores — all DLS matches (expected).
**Decision:** n/a (data phase)
**Notes:** Cricsheet has no batting/bowling hand or DOB — `people.parquet` carries
those columns as nulls (hook per spec 5); needs an external source before ideas
#5 and #17. Free-hit flag not in source; derivable as "ball after a no-ball"
(1088 such balls) in `features.py`. 5-run balls (65) to be folded into `4`.
Impact-Player era visible: 302 in-over replacements total, 261 of them in
2023-24. Kaggle cross-check deferred (optional).

## Run 0000 — 2026-09-02 (Phase 0)
**Hypothesis:** n/a — scaffold only.
**Change:** repo structure, configs, stub modules, test harness skeleton,
metric primitives in `evaluate.py`, portable task runner (`make.py`).
**Result:** `python make.py test` green on stubs.
**Decision:** n/a
**Notes:** No data ingested. Lockbox not yet sealed. `make` unavailable on the
host — using `make.py`. lightgbm/xgboost not installed (deferred to Phase 4).
