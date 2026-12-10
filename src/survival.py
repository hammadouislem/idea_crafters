"""Period-by-period retention (discrete-time Kaplan-Meier).

Unit of time = one paid period of the student's plan (1, 3 or 6 months).

How each student enters the estimator
-------------------------------------
* ``k`` completed renewals  ->  the student paid k+1 periods and survived k transitions
  (observed in ``subscription_renewals``).
* The renewals table never shows churn: every story is cut at ``expires_at``.
  The outcome of the NEXT transition is only known through the train label:
    - train, label 0 -> churn after period k+1           (event at t = k+1)
    - train, label 1 -> came back, counted as period k+2  (censored at t = k+2)
    - test           -> outcome unknown                   (censored at t = k+1)
* Caveat: the label counts a new subscription in ANY room, so the final transition
  is an "any return" rate. Transitions 1..k are pure same-subscription renewals.
  We report both: ``history.same_sub_lower_bound`` and ``history.any_return``.

Why the MAIN estimate uses TRAIN ONLY
-------------------------------------
Test students are censored exactly at their final transition, which is where
nearly all churn happens. Their earlier (survived) transitions would enter the
estimator while their final outcomes stay hidden -> informative censoring that
inflates retention (r1 0.675 with test vs 0.594 train-only). Train is fully
observed (the label closes every story), so it gives an unbiased curve. The
train+test KM is kept in the output only as a documented, biased comparison.

Segments: hazards are shrunk toward the overall hazard at the same period
(pseudo-count ``SHRINK``) so small segments do not produce absurd tails.

Retention at transition t: r_t = S(t) / S(t-1) with S(0)=1. Beyond the last
period with at least ``MIN_AT_RISK`` students, retention is held constant at the
pooled tail rate. E[periods] = 1 + sum_t S(t).
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import config
from .build_features import load_cached

log = logging.getLogger(__name__)
MIN_AT_RISK = 40
TAIL_FROM = 3  # pool transitions >= this index for the tail rate


def student_frame() -> pd.DataFrame:
    """One row per student (train + test) with durations, events and segments."""
    X, y, Xt = load_cached()
    cols = ["n_ren_completed", "duration_months", "price_dzd", "category", "device_type", "region",
            "first_channel", "autorenew", "pay_online_share", "bac_stream", "exp_month"]
    tr = X[cols].copy()
    tr["label"] = y
    tr["split"] = "train"
    te = Xt[cols].copy()
    te["label"] = np.nan
    te["split"] = "test"
    d = pd.concat([tr, te])
    k = d["n_ren_completed"].astype(int)
    d["periods_paid"] = k + 1
    d["duration"] = np.where(d["label"] == 1, k + 2, k + 1)
    d["event"] = (d["label"] == 0).astype(int)
    d["price_tier"] = pd.cut(d["price_dzd"], [0, 2500, 3500, 5000, np.inf],
                             labels=["<=2500", "3000-3500", "4000-5000", ">5000"])
    d["plan"] = d["duration_months"].astype(int).astype(str) + "m"
    return d


SHRINK = 30.0


def km_table(duration: pd.Series, event: pd.Series, max_t: int | None = None,
             prior: pd.DataFrame | None = None) -> pd.DataFrame:
    """Discrete KM: at each period t, hazard = churned_at_t / at_risk_t.

    With ``prior`` (an overall km_table), hazards are shrunk toward the prior hazard
    at the same period: h = (churn + SHRINK * h_prior) / (at_risk + SHRINK).
    """
    max_t = int(max_t or (prior["period"].max() if prior is not None else duration.max()))
    rows, S, var_sum = [], 1.0, 0.0
    for t in range(1, max_t + 1):
        at_risk = int((duration >= t).sum())
        churn = int(((duration == t) & (event == 1)).sum())
        if prior is not None:
            hp = 1 - float(prior.loc[prior["period"] == t, "retention"].iloc[0])
            h = (churn + SHRINK * hp) / (at_risk + SHRINK)
            at_risk_eff = at_risk + SHRINK
        else:
            if at_risk == 0:
                break
            h = churn / at_risk
            at_risk_eff = at_risk
        at_risk = max(at_risk, 0)
        S *= (1 - h)
        if at_risk > churn:
            var_sum += churn / (at_risk * (at_risk - churn))
        se = S * np.sqrt(var_sum)  # Greenwood
        rows.append(dict(period=t, at_risk=at_risk, at_risk_eff=at_risk_eff, churned=churn,
                         retention=1 - h, survival=S,
                         ci_low=max(0.0, S - 1.96 * se), ci_high=min(1.0, S + 1.96 * se)))
    return pd.DataFrame(rows)


def retention_curve(tab: pd.DataFrame, horizon: int = config.MAX_PERIODS) -> dict:
    """Retention by transition with a pooled constant tail; E[periods]."""
    reliable = tab[tab["at_risk_eff"] >= MIN_AT_RISK]
    tail = tab[(tab["period"] >= TAIL_FROM) & (tab["at_risk_eff"] > 0)]
    w = tail["at_risk_eff"]
    tail_r = float(((tail["retention"]) * w).sum() / w.sum()) if len(tail) else float(reliable["retention"].iloc[-1])
    r = list(reliable["retention"])
    r_full = (r + [tail_r] * horizon)[:horizon]  # r_full[0] = r1 (period 1 -> 2)
    S = np.cumprod(r_full)
    exp_periods = 1 + float(S.sum())
    return dict(r=[round(float(x), 4) for x in r], r1=round(float(r_full[0]), 4),
                r2=round(float(r_full[1]), 4), tail_r=round(float(tail_r), 4),
                expected_periods=round(exp_periods, 3),
                survival=[1.0] + [round(float(x), 4) for x in S[:12]])


SEGMENTS = ["plan", "price_tier", "category", "first_channel", "device_type", "region", "autorenew"]


def segment_tables(d: pd.DataFrame, prior: pd.DataFrame) -> dict:
    """Train-only, shrunk KM per segment value."""
    out = {}
    for s in SEGMENTS:
        rows = []
        for val, g in d.groupby(s, observed=True):
            if len(g) < 50:
                continue
            tab = km_table(g["duration"], g["event"], prior=prior)
            cur = retention_curve(tab)
            rows.append(dict(segment=s, value=str(val), n=int(len(g)), n_train=int(len(g)),
                             label_rate=round(float(g["label"].mean()), 4),
                             median_price=float(g["price_dzd"].median()),
                             online_share=round(float(g["pay_online_share"].mean()), 4), **cur))
        out[s] = rows
    return out


def history_retention(d: pd.DataFrame) -> pd.DataFrame:
    """Same-subscription renewal rate from the renewals table only (train+test):
    among students who completed >= t-1 renewals AND whose next transition is observed
    inside the renewal history (i.e. they completed >= t renewals or the label tells us).
    Shown for transparency; equals 'any' except at each student's final transition."""
    rows = []
    tr = d[d["split"] == "train"]
    for t in range(1, 6):
        reached = tr[tr["periods_paid"] >= t]
        n = len(reached)
        same = int((reached["n_ren_completed"] >= t).sum())
        anyret = same + int(((reached["periods_paid"] == t) & (reached["label"] == 1)).sum())
        rows.append(dict(transition=t, n=n, same_sub_lower_bound=round(same / max(n, 1), 4),
                         any_return=round(anyret / max(n, 1), 4)))
    return pd.DataFrame(rows)


def main() -> dict:
    d = student_frame()
    tr = d[d["split"] == "train"]
    tab = km_table(tr["duration"], tr["event"])
    overall = retention_curve(tab)
    # documented biased comparison: train+test with test censored at its final transition
    biased = retention_curve(km_table(d["duration"], d["event"]))
    res = dict(overall=overall, overall_train_plus_censored_test_BIASED=biased,
               km_table=tab.round(4).to_dict(orient="records"),
               history=history_retention(d).to_dict(orient="records"),
               segments=segment_tables(tr, tab),
               notes=["unit = one paid period of the student's plan",
                      "main curve = train only (fully observed); test is censored exactly at its final transition, which would be informative censoring",
                      "final transition uses the 30-day label = any return (any room)",
                      f"tail beyond periods with < {MIN_AT_RISK} at risk: pooled rate of transitions >= {TAIL_FROM}"])
    (config.OUT_DIR / "survival.json").write_text(json.dumps(res, indent=2, default=float))
    log.info("overall r1=%.3f r2=%.3f tail=%.3f E[periods]=%.2f", overall["r1"], overall["r2"],
             overall["tail_r"], overall["expected_periods"])
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    r = main()
    print(pd.DataFrame(r["km_table"]).to_string())
    print(pd.DataFrame(r["history"]).to_string())
    for s, rows in r["segments"].items():
        print(pd.DataFrame(rows)[["value", "n", "label_rate", "r1", "r2", "expected_periods", "median_price"]].to_string())
