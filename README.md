# Idea Crafters: Tutorios Challenge (AI Camp 2026)

Part A predicts `renewed_within_30d` (ROC AUC). Part B asks whether paid ads plus an Explore marketplace are viable, and what would make them so.

| | |
|---|---|
| **CV (OOF ROC AUC)** | **0.858**: rank blend of [LightGBM + CatBoost (10%)] with a tuned spline logistic model (GAM, 50%) on OOF predictions. GAM alone 0.856. Per-fold means: LightGBM 0.855 ± 0.015, CatBoost 0.851 ± 0.014 (5 folds × 3 repeats). |
| **Verdict** | **Not viable in the base case.** A median 3,500 DZD monthly student returns 1.54× the ad cost over their lifetime (3× needed) and 55% of it within two periods. |
| **Fix** | Sell 3-month prepaid bundles from 7,500 DZD (at 9,000 DZD: viable in 99% of bootstrap resamples), and add learning-driven retention actions. |

## Run it

```bash
# Python 3.12 (3.11+ works); data unzipped into data/train, data/test, data/sample_submission.csv
uv venv --python 3.12 .venv && uv pip install -r requirements.txt   # or: pip install -r requirements.txt
python -m src.pipeline          # == make all (about 15 min, mostly CatBoost CV); --fast for a 1-minute smoke run
python -m pytest -q tests       # unit tests: leakage guard, dedupe, KM, economics formulas
python -m src.make_zip          # source zip for submission
```

Outputs land in `outputs/`: `submission.csv`, `oof.csv`, `metrics.json` (per-fold AUC, ablation, params), `leakage_report.json`, `survival.json`, `economics.json`, `explain.json` and `figures/`. The web app is in `web/` (Next.js 15, static). Run `cd web && npm install && npm run build && npm start`. `npm test` checks that the TypeScript formulas match the Python base case.

## Layout

```
src/config.py         paths, seeds, CV settings, Part B business assumptions
src/load.py           typed loading (UTC timestamps), analytics_events de-duplication
src/checks.py         leakage guard: drops and logs any row dated >= expires_at, then asserts
src/features.py       one function per feature family, all relative to expires_at / starts_at
src/build_features.py load -> checks -> features -> cache
src/train.py          repeated stratified CV, nested OOF target encoding, LightGBM + CatBoost rank blend, ablation
src/survival.py       discrete Kaplan-Meier retention per paid period, overall and per segment
src/economics.py      unit economics, viability grid, break-even retention and price, stress test, teacher side
src/explain.py        SHAP, segment renewal gaps, action sizing plugged back into economics
src/tune.py           documented LightGBM hyper-parameter sweep (not in make all)
src/gam.py            spline logistic regression (third model in the blend)
src/tune_optuna.py    Optuna TPE + pruning inside nested CV (make tune; not in make all)
src/evaluate.py       PR-AUC, log loss, Brier, confusion matrices, train/val gap, learning curve, calibration
src/variants.py       equal-CV alternative submissions
src/econometrics.py   logit + LR/interaction tests, VIF, z-tests (Holm), log-rank, Cox, DeLong, Hosmer-Lemeshow
src/robustness.py     bootstrap CIs, tail sensitivity, bundle pricing, quiz paradox, model what-if lifts
src/export_web.py     JSON for web/ + SVG/PNG charts for the slides
src/pipeline.py       end-to-end runner (same steps as the Makefile)
tests/                pytest unit tests
web/                  Next.js results app (Verdict, Model, Retention, Economics, Segments, Actions)
slides/               deck content + chart assets
```

## Part A: preprocessing and leakage decisions

- **Time cut-off.** Every table is checked against the student's `expires_at`. Rows dated at or after it are dropped and logged; the check found 0, and an assert guards it anyway (`outputs/leakage_report.json`).
- **Relative time only.** Features count days before expiry (last 7/14/30 days) or days after start (first 14 days). The one absolute-calendar feature is expiry month/week, for bac seasonality, which is known at prediction time.
- **Duplicates.** `analytics_events` is de-duplicated on every column except `event_id`: 1,122 train rows and 274 test rows dropped.
- **Pending and failed renewal attempts and payments are kept.** They are dated before expiry, so they exist at prediction time. All of them start 30 to 180 days before expiry: they are retries for past periods, not the next one.
- **High-cardinality ids.** `room_id`, `teacher_id` and `wilaya_id` are target-encoded only inside each training fold. The fold's own rows get a nested 5-fold OOF encoding; the validation fold is encoded from the training fold. CatBoost gets the raw ids as categoricals, using its ordered target statistics.
- **Missing values.** Explicit flags for a missing own-room progress row (8% of students), `last_accessed_at`, `avg_rating`, `wilaya_id` and `bac_stream`. `recurring_amount` becomes an auto-renew flag. LightGBM and CatBoost handle the remaining NaNs natively.
- **Dropped columns.** `scope` is always `full` in subscriptions, so it carries no information. There are no 12-month plans.
- **Validation.** RepeatedStratifiedKFold (5 × 3, seed 42). With 4.5k rows the fold-to-fold std is about 0.015 AUC, so we did not tune for gains under that.

**Feature families:** renewal intent, payments, engagement dynamics, learning (including the completion-vs-quiz-score mismatch `cs_*`), cross-room, context (128 columns). See `src/features.py`.

**Ablation** (`metrics.json`, also on the Model page; LightGBM, 5 × 3 CV):

| model | AUC |
|---|---|
| all features | 0.855 |
| without learning | **0.664** |
| without engagement | 0.853 |
| without payments / context / renewal intent / cross-room / target encoding | 0.854–0.855 |

**How the score went from 0.844 to 0.858.**
1. *Completion-vs-quiz-score mismatch features (`cs_*`).* EDA showed renewal is high when completion and quiz score are at the same level (both low or both high) and close to 0 when they diverge. Tree splits only approximate that diagonal, so we added the gap explicitly: +0.006, in all 3 repeats.
2. *Shallower trees.* A small documented sweep (`src/tune.py`) found 3–7 leaves plateau at 0.853–0.855, against 0.850 for 15 leaves and 0.846 for 31. We use 4 leaves, the centre of the plateau: +0.005.
3. *In-fold feature selection (mentor request: fewer variables).* Inside each training fold, features are ranked by LightGBM gain (3 seeds) on that fold's rows only, and the top k are kept. Selecting on the full train set before CV would leak. Sweep, 5×2 CV: all 125 → 0.8546 | top 80 → 0.8548 | 50 → 0.8542 | 35 → 0.8536 | 15 → 0.8527. The final model keeps the **top 80** (same score, 36% fewer variables). A **15-feature compact model** keeps 99.8% of the AUC, and 8 of those 15 are our engineered `cs_*` features.
4. *Spline logistic model (GAM, `src/gam.py`) as a third, structurally different model.* Additive cubic splines on the mismatch features describe the diagonal smoothly where trees use steps. Alone it scores 0.852; rank-blended with the trees it adds about +0.0015 (OOF weight plateau 0.2–0.5). Imputation, knots, scaling and coefficients are all fitted inside each fold.
5. *Blend with CatBoost.* The blend weight is chosen on OOF predictions: +0.001.
6. *Pace and rank-scale mismatch features (candidate v5, `src/experiment_features.py`).* Label-free features computed on train + test pooled: completion per paid period and per month of tenure, items left, and the completion-vs-score gap on a percentile scale (global and within room). Paired against the baseline on the same folds: +0.0006 on the 5×3 CV, then +0.0005 (15/20 folds) and +0.0012 (18/20) on two fresh CV seeds. Peer-relative progress (vs room / subject mean) and stall interactions gave nothing, and a second round on top of v5 (rank gaps on other score versions, within-subject gap, gap × inactivity, watch-hours gap) stayed within −0.0003..0, so the feature space looks saturated. `python -m src.experiment_features --submit` writes `outputs/variants/submission_v5_pace_rankgap.csv`. The expected gain (~+0.0007) is far below leaderboard noise (±0.011), so it is a candidate, not a guaranteed rank change.
7. *Tensor-product spline in the GAM (candidate v6).* A 2D spline on (own completion × quiz score) lets the GAM model the "level match" diagonal directly. Paired on the same folds (`src/experiment_models.py`, OOF of LightGBM / CatBoost / GAM / ExtraTrees / logistic): GAM alone 0.8553 → 0.8561 and full blend +0.0004 in all 3 repeats; fresh CV seeds 7 / 2026: blend +0.0003 / +0.0005. It sits on a plateau (knots 3–5, C 0.01–0.1). Adding the v5 features or other columns as GAM splines made it worse, and ExtraTrees / logistic regression added nothing to the blend. Full-blend OOF AUC per repeat: current 0.8563 / 0.8578 / 0.8573 → v5 0.8567 / 0.8582 / 0.8577 → **v6 0.8571 / 0.8589 / 0.8581**. Build with `python -m src.experiment_features --submit v6` (`fit_predict_gam(..., tensor=True)`; the default GAM is unchanged).

Almost all of the signal is learning progress in the subscribed room. The other families are redundant with it.

**Why the AUC is higher than single features suggest.** Static columns are weak; for example, auto-renew gives 41% vs 40% renewal. The signal is in learning behaviour: own-room completion alone reaches 0.74 AUC. We hunted for a leak and found none, since every behavioural table is cut at `expires_at`.

## Part B: method

- **Retention per period.** A discrete Kaplan–Meier where one step is one paid period of the student's plan. A student with k completed renewals survived k transitions. The train label gives the outcome of the next transition: label 0 means churn at k+1, label 1 means censored at k+2.
- **Cut-off stories.** The renewals table never shows churn, because every story ends at `expires_at`. Train stories are closed by the label, so they are fully observed. Test students are censored exactly at their final transition, which is where almost all churn happens. Pooling them in is informative censoring and inflates r1 from 0.594 to 0.675, so the main curve uses train only. The biased curve is kept in `survival.json` for transparency.
- **Any return vs same-subscription.** The label also counts a new subscription to another room. Both pay the platform, so economics uses any return. The same-subscription lower bound is reported alongside.
- **Tail and segments.** Periods with fewer than 40 students at risk use the pooled retention of periods ≥ 3. Segment hazards are shrunk toward the overall curve with 30 pseudo-students.
- **Economics.** `c′ = commission − 2% × online share`, where online share is measured on paid value (6.8%), not on attempts (22%). Platform lifetime is `c′·P·E`, teacher lifetime is `(1−c)·P·E`. Viable means `c′PE ≥ 3A` and `c′P(1+r1) ≥ A`. Break-even constant retention is `r* = 1 − c′P/(3A)`. Minimum price is `max(A/(c′(1+r1)), 3A/(c′E))`.
- **Payback floor.** Since r1 ≤ 1, payback needs `P ≥ A/(2c′) ≈ 5,027 DZD`. No retention action can make a cheaper plan pay back in two periods.
- **Action sizing (model what-if).** Each weak-segment student gets the driver features of a random strong-segment donor. The Part A model re-predicts with every other feature fixed, and we assume the action moves 30% of weak students (the adoption rate, a stated assumption). The lift becomes a proportional churn reduction applied to every period. This controls for the other features, unlike a raw gap, but it is still observational. The naive gap × closure lift is reported next to it: +5.9 vs +10.0 points total.

### Key numbers (base case: A = 2,500 DZD, 25% commission)

| | value |
|---|---|
| r1 / r2 / tail | 59.4% / 76.3% / 83.9% |
| E[paid periods] | 4.43 |
| Median price per period | 3,500 DZD (1-month 3,500 · 3-month 3,000 · 6-month 7,000) |
| Lifetime platform share ÷ ad cost | 1.54× (need 3×) |
| 2-period payback | 1,387 DZD of 2,500 (55%) |
| Break-even constant retention r* | 88.4% |
| Minimum viable price | 6,807 DZD per period; 3.6% of students pay that |
| Best corner (A = 1,500, c = 30%) | viable for the median student (3.1×) and 70% of students |
| Ad students retain 20% less | fails even in the best corner |
| 3-month bundle at 9,000 DZD | 3.74×, 134% payback: **viable** |

### Robustness (`src/robustness.py`, `outputs/robustness.json`)

- **Bootstrap (300 resamples of students).** Each plan's curve is shrunk toward the overall curve of the same resample. The base case is viable in **0%** of resamples, the 1-month plan in 0% and the 6-month plan in 7% (it passes 3× but misses payback). The **3-month bundle at 9,000 DZD is viable in 99%** (lifetime 3.2–4.4×, payback 131–137%, 90% intervals).
- **Tail sensitivity.** Setting retention after period 3 anywhere from 0.70 to 0.92 never makes the base case viable. Payback depends only on r1, which is measured on all 4,528 students.
- **Bundle pricing.** The cheapest viable 3-month bundle is 7,500 DZD, a 29% discount on 3 × monthly. At 9,000 DZD the bundle can lose up to 20% of buyers and stay viable, since the ad cost per paying student rises as 1/(1 − drop). 15% of students already choose 3- or 6-month plans.
- **Quiz paradox.** Within completion tiers, high scorers who keep progressing renew 96% of the time and high scorers who stall renew 1%. Low scorers renew about 46% whatever their completion. The signal is "capable students who stall leave", which is targetable (4.6% of students).

### Model evaluation and nested tuning (`src/evaluate.py`, `src/tune_optuna.py`)

| check | result |
|---|---|
| Metrics on OOF probabilities | ROC-AUC 0.856, PR-AUC 0.827 (baseline 0.40), log loss 0.446 (baseline 0.673), Brier 0.146, Brier skill 0.39 |
| Over/under-fitting | train AUC 0.890 vs validation 0.854 (gap 0.036); learning curve flattens (0.812 at 10% of the data, 0.849 at 50%, 0.855 at 100%) |
| Calibration | reliability curve near the diagonal; Platt and isotonic recalibration, cross-validated on OOF predictions, do not lower Brier, so raw probabilities are kept |
| Business threshold (fixed in advance) | flag the 30% least likely to renew: 91% precision on churners, 45% recall |
| Nested CV: Optuna TPE + median pruner (40 trials, 3-fold inner) inside a 5-fold outer loop | tuned 0.8549 ± 0.0105 vs hand-picked 0.8556 ± 0.0110 on the same outer folds (tuned wins 1 of 5), so we **keep the current parameters**. The unbiased estimate of our procedure, 0.856, matches the reported CV, so tuning did not inflate it. |

**Generalization (public → private leaderboard).** No decision was made on the leaderboard: features, parameters, blend weight and feature selection were all chosen on CV. The public score (≈ 0.844) lies within CV 0.856 ± 0.015, and nested CV shows no tuning optimism.

### Econometric tests (`src/econometrics.py`, `outputs/econometrics.json`, app page "Statistical tests")

| question | test | result |
|---|---|---|
| Which drivers matter, all else equal? | Logit with HC1 robust SEs, 12 drivers; LR test vs null | pseudo-R² 0.18, LR p ≈ 1e-220. Significant: completion (OR 1.32 per +10 pts), took a quiz (1.87), active in last 14 days (1.34), days since last access (0.88 per week), mobile app (1.29), payment friction (0.80), auto-renew (1.27, p = 0.015). Not significant: price, plan length, channel, completed renewals, other rooms |
| Is the completion × score "diagonal" real? | Interaction term + LR test (quiz-takers) | χ² = 811, p ≈ 1e-178; pseudo-R² 0.26 → 0.48 |
| Multicollinearity? | VIF | max 1.95 |
| Which segment gaps are real? | Two-proportion z-tests, Holm correction | significant: completion, recent activity, quizzes, live sessions, renewals, mobile app, stalled high scorers. Not significant: auto-renew (raw), payment friction, cross-room, online channel |
| Do retention curves differ by segment? | Multivariate log-rank, Holm | only plan length differs significantly; subject, region, channel, device, auto-renew do not |
| What changes the speed of leaving? | Cox PH (concordance 0.72) | completion HR 0.83 per +10 pts, recent activity 0.79, mobile 0.88; longer plans 1.27 per period |
| Is the model better than a classic logit? | DeLong test on OOF AUCs | 0.856 vs 0.761, p ≈ 5e-59; AUC 95% CI 0.845–0.867 |
| Are the probabilities calibrated? | Hosmer–Lemeshow (10 groups) | χ² = 9.2, p = 0.33 (no miscalibration); Brier 0.146 |

These numbers are from the run before in-fold selection; `outputs/econometrics.json` holds the current ones.

### Assumptions and limits

- Business assumptions come from the brief (`src/config.py`).
- Students in this data mostly arrived through their own teacher. Ad-acquired students probably retain less, which the stress test covers.
- Action lifts come from a model what-if on observational data, not experiments. The 30% adoption rate is a judgement call.
- 6-month plan retention rests on 273 students and is shrunk toward the overall curve. The bootstrap shows the uncertainty.
- The bundle assumes 3-month retention carries over to students who would otherwise buy monthly.
