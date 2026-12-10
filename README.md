# Idea Crafters: Tutorios Challenge (AI Camp 2026)

Part A predicts `renewed_within_30d` (ROC AUC). Part B asks whether paid ads plus an Explore marketplace are viable, and what would make them so.

| | |
|---|---|
| **CV (OOF ROC AUC)** | **__AUC__** (LightGBM alone __LGB__ ± __STD__ over 5 folds × 3 repeats) |
| **Verdict** | **Not viable in the base case.** A median 3,500 DZD monthly student returns 1.54× the ad cost over their lifetime (3× needed) and 55% of it within two periods. |
| **Fix** | Sell 3-month prepaid bundles priced at ≥ 5,000 DZD per paid period, and add learning-driven retention actions. |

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

**Feature families:** renewal intent, payments, engagement dynamics, learning, cross-room, context (116 columns). See `src/features.py`.

**Ablation** (`metrics.json`, also on the Model page): __ABLATION__

**Why the AUC is higher than single features suggest.** Static columns are weak; for example, auto-renew gives 41% vs 40% renewal. The signal is in learning behaviour: own-room completion alone reaches 0.74 AUC. We hunted for a leak and found none, since every behavioural table is cut at `expires_at`.

## Part B: method

- **Retention per period.** A discrete Kaplan–Meier where one step is one paid period of the student's plan. A student with k completed renewals survived k transitions. The train label gives the outcome of the next transition: label 0 means churn at k+1, label 1 means censored at k+2.
- **Cut-off stories.** The renewals table never shows churn, because every story ends at `expires_at`. Train stories are closed by the label, so they are fully observed. Test students are censored exactly at their final transition, which is where almost all churn happens. Pooling them in is informative censoring and inflates r1 from 0.594 to 0.675, so the main curve uses train only. The biased curve is kept in `survival.json` for transparency.
- **Any return vs same-subscription.** The label also counts a new subscription to another room. Both pay the platform, so economics uses any return. The same-subscription lower bound is reported alongside.
- **Tail and segments.** Periods with fewer than 40 students at risk use the pooled retention of periods ≥ 3. Segment hazards are shrunk toward the overall curve with 30 pseudo-students.
- **Economics.** `c′ = commission − 2% × online share`, where online share is measured on paid value (6.8%), not on attempts (22%). Platform lifetime is `c′·P·E`, teacher lifetime is `(1−c)·P·E`. Viable means `c′PE ≥ 3A` and `c′P(1+r1) ≥ A`. Break-even constant retention is `r* = 1 − c′P/(3A)`. Minimum price is `max(A/(c′(1+r1)), 3A/(c′E))`.
- **Payback floor.** Since r1 ≤ 1, payback needs `P ≥ A/(2c′) ≈ 5,027 DZD`. No retention action can make a cheaper plan pay back in two periods.
- **Action sizing (heuristic, stated as such).** Lift = weak-segment share × observed gap × closure (25–40%, discounted for self-selection). The lift becomes a proportional churn reduction applied to every period, then goes back through the economics.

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

### Assumptions and limits

- Business assumptions come from the brief (`src/config.py`).
- Students in this data mostly arrived through their own teacher. Ad-acquired students probably retain less, which the stress test covers.
- Action lifts come from observed correlations, not experiments. The closure factors are judgement calls.
- 6-month plan retention rests on 273 students and is shrunk toward the overall curve.
