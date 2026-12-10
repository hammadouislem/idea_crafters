"""Robustness checks for Part B (answers the weak spots of the first analysis).

1. Bootstrap (students resampled with replacement) of the train KM curve, overall and
   per plan length -> 90% intervals for r1, E[periods], lifetime multiple, and the
   share of bootstrap draws in which the base-case verdict holds.
2. Tail sensitivity: verdict when the retention after period 3 is set to 0.70 ... 0.92.
3. Bundle: cheapest viable 3-month bundle price, and the maximum drop in conversion
   the bundle can absorb (ad cost per PAYING student rises as 1 / (1 - drop)).
4. Quiz paradox: renewal rate by quiz score within completion tiers.
5. Model-based action lifts ("what-if"): weak-segment students receive the driver
   features of a random strong-segment donor; the Part A model re-predicts with every
   other feature held fixed. Lift = adoption x mean change in predicted renewal over
   all students. Still observational (no experiment), but it controls for every other
   feature instead of using a raw segment gap.
"""
from __future__ import annotations

import json
import logging

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, economics
from .build_features import load_cached
from .features import ID_COLS
from .survival import km_table, retention_curve, student_frame
from .train import target_encode

log = logging.getLogger(__name__)
N_BOOT = 300
ADOPTION = 0.30  # share of weak-segment students an action actually moves (stated assumption)

ACTION_FEATURES: dict[str, dict] = {
    "completion": dict(
        cols=["own_completion", "own_completed_items", "own_watch_hours", "own_watch_h_per_day"],
        weak=lambda X: X["own_completion"].fillna(0) < X["own_completion"].median()),
    "reengage": dict(
        cols=["ev_last7", "ev_last14", "ev_last30", "ev_days_since_last", "ev_active_days_last30",
              "own_days_since_access", "ev_video_start_last14", "ev_last7_share", "ev_trend_14",
              "ev_search_last14", "ev_live_join_last14", "ev_quiz_start_last14"],
        weak=lambda X: X["ev_last14"] == 0),
    "quiz_live": dict(
        cols=["quiz_n", "quiz_n_distinct", "quiz_last14", "quiz_days_since_last", "quiz_retry_share",
              "quiz_inprogress_share", "quiz_tab_switch_mean", "quiz_time_min_median", "quiz_score_mean",
              "quiz_score_last", "quiz_score_own", "quiz_score_first", "quiz_score_max", "ev_quiz_start", "ev_live_join"],
        weak=lambda X: X["quiz_n"] == 0),
    "onboarding": dict(
        cols=["ev_first14", "ev_trend_14"],
        weak=lambda X: X["ev_first14"] < X["ev_first14"].median()),
    "payment": dict(
        cols=["pay_bad_share", "pay_n_failed", "pay_n_rejected", "pay_attempts_per_completed",
              "first_period_attempts", "last_bad_pay_days_before_exp", "last_pay_status", "pay_n_attempts"],
        weak=lambda X: X["pay_bad_share"].fillna(0) > 0),
    "stalled_high_scorers": dict(
        cols=["own_completion", "own_completed_items", "own_watch_hours", "own_watch_h_per_day"],
        weak=lambda X: (X["quiz_score_mean"] >= X["quiz_score_mean"].quantile(2 / 3))
        & (X["own_completion"].fillna(0) < X["own_completion"].quantile(1 / 3))),
}


# --------------------------------------------------------------------------- 1. bootstrap
def bootstrap(d: pd.DataFrame, online: float, prices: dict[str, float], bundle_price: float) -> dict:
    """Same estimator as the point estimates: overall = plain KM; plans = KM shrunk toward
    the overall curve of the SAME bootstrap draw (so shrinkage uncertainty is included)."""
    rng = np.random.default_rng(config.SEED)
    out: dict[str, dict] = {}
    groups = {"overall": d, **{f"{p}m": g for p, g in d.groupby("duration_months")},
              "bundle_3m": d[d["duration_months"] == 3]}
    prices = {**prices, "bundle_3m": bundle_price}
    for name, g in groups.items():
        P = prices[name]
        draws = []
        rng_g = np.random.default_rng(config.SEED)  # same overall draws for every group
        for _ in range(N_BOOT):
            ob = d.iloc[rng_g.integers(0, len(d), len(d))]
            prior = km_table(ob["duration"], ob["event"])
            if name == "overall":
                cur = retention_curve(prior)
            else:
                b = g.iloc[rng.integers(0, len(g), len(g))]
                cur = retention_curve(km_table(b["duration"], b["event"], prior=prior))
            v = economics.evaluate(P, config.AD_COST_BASE, config.COMMISSION_BASE, online, cur["r1"],
                                   cur["expected_periods"])
            draws.append((cur["r1"], cur["expected_periods"], v.ltv_multiple, v.payback_2p / v.ad_cost,
                          v.viable, v.pass_ltv, v.pass_payback))
        a = np.array(draws, dtype=float)
        q = lambda i: [round(float(np.quantile(a[:, i], 0.05)), 3), round(float(np.quantile(a[:, i], 0.95)), 3)]  # noqa: E731
        out[name] = dict(n=int(len(g)), price=P, r1_90ci=q(0), expected_periods_90ci=q(1), ltv_multiple_90ci=q(2),
                         payback_ratio_90ci=q(3), p_viable=round(float(a[:, 4].mean()), 3),
                         p_pass_ltv=round(float(a[:, 5].mean()), 3), p_pass_payback=round(float(a[:, 6].mean()), 3))
        log.info("bootstrap %-8s r1 %s E %s LTVx %s P(viable)=%.2f", name, q(0), q(1), q(2), a[:, 4].mean())
    return out


# --------------------------------------------------------------------------- 2. tail
def tail_sensitivity(r: list[float], online: float, P: float) -> list[dict]:
    rows = []
    for tail in (0.70, 0.75, 0.80, 0.84, 0.88, 0.92):
        rr = r[:2]  # r1, r2 are well estimated (>= 2,688 / 976 at risk ... r2 uses 2,688)
        E = economics.expected_periods(rr, tail)
        v = economics.evaluate(P, config.AD_COST_BASE, config.COMMISSION_BASE, online, r[0], E)
        rows.append(dict(tail=tail, expected_periods=round(E, 3), ltv_multiple=round(v.ltv_multiple, 3),
                         payback_ratio=round(v.payback_2p / v.ad_cost, 3), viable=v.viable))
    return rows


# --------------------------------------------------------------------------- 3. bundle
def bundle_analysis(surv: dict, online: float, monthly: float) -> dict:
    p3 = next(x for x in surv["segments"]["plan"] if x["value"] == "3m")
    E3, r1 = p3["expected_periods"], p3["r1"]
    c = economics.net_take(config.COMMISSION_BASE, online)
    A = config.AD_COST_BASE
    p_min = max(A / (c * (1 + r1)), 3 * A / (c * E3))
    rows = []
    for price in range(6000, 12001, 500):
        v = economics.evaluate(price, A, config.COMMISSION_BASE, online, r1, E3)
        # conversion drop x raises ad cost per paying student to A / (1 - x)
        max_drop = max(0.0, 1 - max(A / v.payback_2p, 3 * A / v.platform_ltv))
        rows.append(dict(price=price, discount_vs_3_months=round(1 - price / (3 * monthly), 3),
                         ltv_multiple=round(v.ltv_multiple, 3), payback_ratio=round(v.payback_2p / A, 3),
                         viable=v.viable, max_conversion_drop=round(max_drop, 3)))
    return dict(r1_3m=r1, expected_periods_3m=E3, min_viable_price=round(p_min, 0),
                min_viable_price_rounded=int(np.ceil(p_min / 500) * 500), grid=rows)


def plan_mix(X: pd.DataFrame) -> dict:
    return {f"{int(k)}m": round(float(v), 4) for k, v in X["duration_months"].value_counts(normalize=True).items()}


# --------------------------------------------------------------------------- 4. quiz paradox
def quiz_paradox(X: pd.DataFrame, y: pd.Series) -> dict:
    d = X[["quiz_score_mean", "own_completion"]].assign(y=y).dropna(subset=["quiz_score_mean"])
    d["completion"] = pd.qcut(d["own_completion"].fillna(0), 3, labels=["low", "mid", "high"])
    d["score"] = pd.qcut(d["quiz_score_mean"], 3, labels=["low", "mid", "high"])
    rate = d.pivot_table(index="completion", columns="score", values="y", aggfunc="mean", observed=True)
    n = d.pivot_table(index="completion", columns="score", values="y", aggfunc="size", observed=True)
    cells = [dict(completion=str(c), score=str(s), rate=round(float(rate.loc[c, s]), 4), n=int(n.loc[c, s]))
             for c in rate.index for s in rate.columns]
    return dict(cells=cells, n_quiz_takers=int(len(d)),
                stalled_high_scorers_share_of_all=round(float(n.loc["low", "high"] / len(X)), 4))


# --------------------------------------------------------------------------- 5. what-if lifts
def _model_matrix(X: pd.DataFrame, y: pd.Series) -> tuple[lgb.Booster, list[str], pd.DataFrame]:
    cols = pd.read_csv(config.CACHE_DIR / "lgb_full_columns.csv").iloc[:, 0].tolist()
    booster = lgb.Booster(model_file=str(config.CACHE_DIR / "lgb_full.txt"))
    base_cols = [c for c in cols if not c.startswith("te_")]
    enc, _ = target_encode(X, y, X.iloc[:5], ID_COLS, config.SEED)
    return booster, cols, X[base_cols].join(enc)[cols]


def _recompute_derived(M: pd.DataFrame) -> pd.DataFrame:
    """Keep derived completion x score features consistent after a what-if swap."""
    if "own_completion" not in M:
        return M
    comp = M["own_completion"].fillna(0) / 100
    for sfx in ["mean", "last", "own", "first"]:
        src = f"quiz_score_{sfx}"
        if src in M:
            if f"cs_gap_{sfx}" in M:
                M[f"cs_gap_{sfx}"] = (comp - M[src]).abs()
            if f"cs_signed_{sfx}" in M:
                M[f"cs_signed_{sfx}"] = comp - M[src]
    if "cs_product" in M and "quiz_score_mean" in M:
        M["cs_product"] = comp * M["quiz_score_mean"]
    return M


def whatif_lifts(X: pd.DataFrame, y: pd.Series, r1: float) -> list[dict]:
    booster, cols, M = _model_matrix(X, y)
    p0 = booster.predict(M)
    rng = np.random.default_rng(config.SEED)
    out = []
    for name, spec in ACTION_FEATURES.items():
        weak = spec["weak"](X).to_numpy()
        strong_idx = np.flatnonzero(~weak)
        weak_idx = np.flatnonzero(weak)
        fcols = [c for c in spec["cols"] if c in M.columns]
        deltas = []
        for _ in range(5):  # average over donor draws
            M2 = M.copy()
            donors = rng.choice(strong_idx, size=len(weak_idx), replace=True)
            for c in fcols:
                vals = M[c].iloc[donors].to_numpy()
                if isinstance(M[c].dtype, pd.CategoricalDtype):
                    M2.iloc[weak_idx, M2.columns.get_loc(c)] = pd.Categorical(vals, categories=M[c].cat.categories)
                else:
                    M2.iloc[weak_idx, M2.columns.get_loc(c)] = vals
            M2 = _recompute_derived(M2)
            deltas.append(booster.predict(M2)[weak_idx] - p0[weak_idx])
        d = np.mean(deltas, axis=0)
        full_move_pop = float(d.sum() / len(X))  # if EVERY weak student moved
        lift = ADOPTION * full_move_pop
        out.append(dict(action=name, weak_share=round(float(weak.mean()), 4),
                        mean_delta_weak=round(float(d.mean()), 4),
                        full_move_lift=round(full_move_pop, 4), lift=round(lift, 4),
                        lift_on_r1_scale=round(lift * (1 - r1) / (1 - y.mean()), 4)))
        log.info("what-if %-22s weak %.0f%% mean dP(weak)=%+.3f -> lift %.3f", name, 100 * weak.mean(), d.mean(), lift)
    return out


def main() -> dict:
    X, y, _ = load_cached()
    surv = json.loads((config.OUT_DIR / "survival.json").read_text())
    econ = json.loads((config.OUT_DIR / "economics.json").read_text())
    online, P = econ["online_share"], econ["base_overall"]["price"]
    d = student_frame()
    tr = d[d["split"] == "train"]
    prices = {"overall": P, **{k: v["price"] for k, v in econ["base_by_plan"].items()}}
    bundle_price = round(2.6 * P / 500) * 500
    res = dict(
        bootstrap=bootstrap(tr, online, prices, bundle_price),
        tail_sensitivity=tail_sensitivity(surv["overall"]["r"], online, P),
        bundle=bundle_analysis(surv, online, P),
        plan_mix=plan_mix(X),
        quiz_paradox=quiz_paradox(X, y),
        whatif=whatif_lifts(X, y, surv["overall"]["r1"]),
        adoption=ADOPTION, n_boot=N_BOOT,
    )
    (config.OUT_DIR / "robustness.json").write_text(json.dumps(res, indent=2, default=float))
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    r = main()
    print(pd.DataFrame(r["tail_sensitivity"]).to_string())
    b = r["bundle"]
    print("bundle min price", b["min_viable_price"], b["min_viable_price_rounded"])
    print(pd.DataFrame(b["grid"]).to_string())
    print("plan mix", r["plan_mix"])
    print(pd.DataFrame(r["whatif"]).to_string())
