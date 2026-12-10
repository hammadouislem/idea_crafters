"""Drivers of renewal (SHAP + segment gaps) and action sizing.

Lift estimation (model-based what-if, see ``robustness.whatif_lifts``):
    weak-segment students receive the driver features of a random strong-segment donor,
    the Part A model re-predicts with every other feature fixed, and 30% of the weak
    students are assumed to be moved (adoption). This controls for the other features,
    unlike the raw segment gap, but it is still observational, not an experiment.
    The naive "gap x closure" lift is kept for comparison. A lift on the renewal label
    becomes a proportional churn reduction k = lift / (1 - mean label) on every period.
"""
from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap

from . import config, economics
from .build_features import load_cached
from .features import ID_COLS, group_of
from .robustness import whatif_lifts
from .train import target_encode

log = logging.getLogger(__name__)


def shap_importance(X: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = pd.read_csv(config.CACHE_DIR / "lgb_full_columns.csv").iloc[:, 0].tolist()
    booster = lgb.Booster(model_file=str(config.CACHE_DIR / "lgb_full.txt"))
    base_cols = [c for c in cols if not c.startswith("te_")]
    enc, _ = target_encode(X, y, X.iloc[:5], ID_COLS, config.SEED)
    M = X[base_cols].join(enc)[cols]
    sv = shap.TreeExplainer(booster).shap_values(M)
    sv = sv[1] if isinstance(sv, list) else sv
    imp = pd.DataFrame({"feature": cols, "mean_abs_shap": np.abs(sv).mean(axis=0)})
    # direction: correlation between feature value and its SHAP value (numeric only)
    dirs = []
    for i, c in enumerate(cols):
        v = pd.to_numeric(M[c], errors="coerce") if str(M[c].dtype) != "category" else None
        if v is None or v.notna().sum() < 50 or v.nunique() < 2:
            dirs.append(None)
        else:
            m = v.notna().to_numpy()
            dirs.append(float(np.corrcoef(v[m], sv[m, i])[0, 1]))
    imp["direction"] = dirs
    imp["group"] = [group_of(c.replace("te_", "")) if not c.startswith("te_") else "context" for c in cols]
    imp = imp.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    grp = imp.groupby("group")["mean_abs_shap"].sum().sort_values(ascending=False).reset_index()
    return imp, grp


def _rate(y: pd.Series, mask: pd.Series) -> tuple[float, int]:
    return float(y[mask].mean()), int(mask.sum())


def segment_gaps(X: pd.DataFrame, y: pd.Series) -> list[dict]:
    """Observed renewal-label gaps on actionable drivers (train)."""
    q = lambda c, p: X[c].quantile(p)  # noqa: E731
    # cross-fitted room renewal rate: estimated on the OTHER half of students (2-fold),
    # shrunk to the prior. (Leave-one-out is biased here: removing the student's own
    # label pushes the room rate down exactly when y=1.)
    from sklearn.model_selection import StratifiedKFold
    room_loo = pd.Series(np.nan, index=X.index)
    for a, b in StratifiedKFold(2, shuffle=True, random_state=config.SEED).split(X, y):
        g = y.iloc[a].groupby(X["room_id"].iloc[a]).agg(["sum", "count"])
        rate = (g["sum"] + 10 * y.mean()) / (g["count"] + 10)
        room_loo.iloc[b] = X["room_id"].iloc[b].map(rate).fillna(y.mean()).to_numpy()
    defs = [
        ("Own-room completion", "own_completion", X["own_completion"].fillna(0) >= q("own_completion", 0.5),
         "completion >= median", "completion < median / missing"),
        ("Activity in last 14 days", "ev_last14", X["ev_last14"] > 0, "active in last 14 days", "silent last 14 days"),
        ("First-14-day activation", "ev_first14", X["ev_first14"] >= q("ev_first14", 0.5),
         "first 2 weeks >= median", "first 2 weeks < median"),
        ("Completed renewals", "n_ren_completed", X["n_ren_completed"] >= 1, ">= 1 renewal", "never renewed"),
        ("Auto-renew", "autorenew", X["autorenew"] == 1, "auto-renew on", "auto-renew off"),
        ("Payment friction", "pay_bad_share", X["pay_bad_share"].fillna(0) == 0, "no failed/rejected payment",
         ">= 1 failed/rejected payment"),
        ("Cross-room activity", "n_other_rooms", X["n_other_rooms"] >= 1, "uses >= 1 other room", "single room"),
        ("Quiz engagement", "quiz_n", X["quiz_n"] > 0, "took a quiz", "no quiz"),
        ("Live sessions", "ev_live_join", X["ev_live_join"] > 0, "joined a live", "never joined a live"),
        ("Room retention quality", "room_loo_rate", room_loo >= room_loo.median(),
         "room in top half (cross-fitted renewal rate)", "room in bottom half"),
    ]
    out = []
    hs = X["quiz_score_mean"] >= X["quiz_score_mean"].quantile(2 / 3)
    stalled = hs & (X["own_completion"].fillna(0) < X["own_completion"].quantile(1 / 3))
    progressing = hs & ~stalled
    out.append(dict(driver="Stalled high scorers", feature="own_completion | high quiz score",
                    strong_label="high scorer, completion >= bottom third", weak_label="high scorer, completion in bottom third",
                    strong_rate=round(float(y[progressing].mean()), 4), weak_rate=round(float(y[stalled].mean()), 4),
                    gap=round(float(y[progressing].mean() - y[stalled].mean()), 4),
                    weak_share=round(float(stalled.mean()), 4), n_strong=int(progressing.sum()), n_weak=int(stalled.sum())))
    for name, col, strong, s_lab, w_lab in defs:
        rs, ns = _rate(y, strong)
        rw, nw = _rate(y, ~strong)
        out.append(dict(driver=name, feature=col, strong_label=s_lab, weak_label=w_lab,
                        strong_rate=round(rs, 4), weak_rate=round(rw, 4), gap=round(rs - rw, 4),
                        weak_share=round(nw / len(y), 4), n_strong=ns, n_weak=nw))
    return out


ACTIONS = [
    dict(id="reengage", title="Re-engagement in the final 14 days",
         driver="Activity in last 14 days", lever="product",
         what="Trigger push/WhatsApp nudges + a teacher 'next chapter' message when a student is silent 7 days "
              "before expiry; use the Part A model score to target the 30% lowest-probability students.",
         closure=0.35),
    dict(id="onboarding", title="First-week activation",
         driver="First-14-day activation", lever="onboarding",
         what="Guided first session: plan the first 3 videos + 1 quiz within 72h, streak reminders in week 1.",
         closure=0.30),
    dict(id="completion", title="Completion path & progress goals",
         driver="Own-room completion", lever="content",
         what="Chapter checklists, weekly progress goal tied to the bac calendar, teacher shout-outs at 25/50/75%.",
         closure=0.25),
    dict(id="payment", title="Remove offline receipt friction",
         driver="Payment friction", lever="payment",
         what="AI receipt pre-check with instant feedback (photo quality, amount), 24h grace access while a "
              "receipt is reviewed, BaridiMob deep link for renewals.",
         closure=0.40),
    dict(id="explore_rank", title="Rank Explore by retention, not reviews",
         driver="Room retention quality", lever="explore",
         what="Order Explore by each room's 2nd-period retention (shrunk), show it as a badge, and coach "
              "bottom-half teachers; marketplace students land in rooms that keep students.",
         closure=0.25),
    dict(id="stalled_high_scorers", title="Advanced track for stalled high scorers",
         driver="Stalled high scorers", lever="content",
         what="Students in the top third of quiz scores but bottom third of completion renew 1% of the time "
              "(vs 96% when they keep progressing). Detect them in week 2 and unlock a harder chapter, past bac "
              "papers or a next-level room instead of more of the same.",
         closure=0.25),
    dict(id="quiz_live", title="Weekly quiz + live-session habit",
         driver="Quiz engagement", lever="content",
         what="One short graded quiz per chapter and a weekly live slot announced in-app; students without a "
              "quiz by day 10 get a 5-question warm-up.",
         closure=0.25),
]


def size_actions(gaps: list[dict], econ: dict, whatif: list[dict], y_mean: float) -> tuple[list[dict], dict]:
    """Lifts come from the model-based what-if (robustness.whatif_lifts): weak-segment students take the
    driver features of strong-segment donors, the Part A model re-predicts, ADOPTION of them are moved.
    The naive gap x closure lift is kept only for comparison. A lift on the renewal label becomes a
    proportional churn reduction k = lift / (1 - mean label), applied to every period."""
    g = {x["driver"]: x for x in gaps}
    w = {x["action"]: x for x in whatif}
    ret = econ["retention"]
    online = econ["online_share"]
    P = econ["base_overall"]["price"]
    rows = []
    for a in ACTIONS:
        d = g[a["driver"]]
        naive = max(0.0, d["weak_share"] * d["gap"] * a["closure"])
        lift = max(0.0, w[a["id"]]["lift"]) if a["id"] in w else 0.0
        evidence = ("none" if a["id"] not in w or lift < 0.001 or d["gap"] < 0.02
                    else "strong" if lift >= 0.01 else "weak")
        rows.append(a | dict(observed_gap=d["gap"], weak_share=d["weak_share"], lift=round(lift, 4),
                             naive_lift=round(naive, 4), evidence=evidence,
                             full_move_lift=w[a["id"]]["full_move_lift"] if a["id"] in w else 0.0))
    total = sum(r["lift"] for r in rows)

    def scen(delta: float, price: float, r: list[float] = ret["r"], tail: float = ret["tail_r"]) -> dict:
        k = delta / (1 - y_mean)
        rr = [1 - (1 - x) * (1 - k) for x in r]
        E = economics.expected_periods(rr, 1 - (1 - tail) * (1 - k))
        v = economics.evaluate(price, config.AD_COST_BASE, config.COMMISSION_BASE, online, rr[0], E)
        return dict(r1=round(rr[0], 4), expected_periods=round(E, 3), ltv_multiple=round(v.ltv_multiple, 3),
                    payback_ratio=round(v.payback_2p / v.ad_cost, 3), viable=v.viable,
                    r_star=round(v.r_star_const, 4))

    for r in rows:
        r["scenario_1m"] = scen(r["lift"], P)
    surv = json.loads((config.OUT_DIR / "survival.json").read_text())
    plan3 = next(x for x in surv["segments"]["plan"] if x["value"] == "3m")
    plan3_r, plan3_tail = plan3["r"], plan3["tail_r"]
    bundle_price = round(2.6 * P / 500) * 500
    scenarios = dict(
        today=scen(0.0, P),
        all_actions_1m=scen(total, P),
        bundle_3m_no_actions=scen(0.0, bundle_price, plan3_r, plan3_tail) | {"price": bundle_price},
        bundle_3m_all_actions=scen(total, bundle_price, plan3_r, plan3_tail) | {"price": bundle_price},
    )
    return rows, dict(total_lift=round(total, 4), total_naive_lift=round(sum(r["naive_lift"] for r in rows), 4),
                      lift_method="model what-if, 30% adoption", scenarios=scenarios,
                      payback_floor_price=round(config.AD_COST_BASE / (2 * economics.net_take(
                          config.COMMISSION_BASE, online)), 0))


def main() -> dict:
    X, y, _ = load_cached()
    imp, grp = shap_importance(X, y)
    gaps = segment_gaps(X, y)
    econ = json.loads((config.OUT_DIR / "economics.json").read_text())
    surv = json.loads((config.OUT_DIR / "survival.json").read_text())
    whatif = whatif_lifts(X, y, surv["overall"]["r1"])
    actions, summary = size_actions(gaps, econ, whatif, float(y.mean()))
    res = dict(shap_top=imp.head(25).round(5).to_dict(orient="records"),
               shap_groups=grp.round(5).to_dict(orient="records"),
               segment_gaps=gaps, actions=actions, action_summary=summary)
    (config.OUT_DIR / "explain.json").write_text(json.dumps(res, indent=2, default=float))
    log.info("top SHAP: %s", imp.head(10)["feature"].tolist())
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    r = main()
    print(pd.DataFrame(r["shap_top"]).head(15).to_string())
    print(pd.DataFrame(r["shap_groups"]).to_string())
    print(pd.DataFrame(r["segment_gaps"])[["driver", "strong_rate", "weak_rate", "gap", "weak_share"]].to_string())
    print(pd.DataFrame(r["actions"])[["id", "observed_gap", "weak_share", "naive_lift", "lift", "evidence"]].to_string())
    print(json.dumps(r["action_summary"], indent=1))
