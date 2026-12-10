"""Econometric and statistical tests behind the Part A / Part B claims.

1. Logistic regression (statsmodels Logit, HC1 robust standard errors) of the renewal label
   on interpretable drivers: odds ratios, 95% CIs, p-values, McFadden pseudo-R2, and a
   likelihood-ratio test against the intercept-only model.
2. Interaction test (quiz-takers): does the effect of completion depend on the quiz score?
   completion x score term + LR test of the nested models (tests the "diagonal").
3. Multicollinearity: variance inflation factors (VIF) of the logit regressors.
4. Segment gaps: two-proportion z-tests with Holm correction for multiple testing.
5. Survival: multivariate log-rank tests of retention curves by segment, and a Cox
   proportional-hazards model (hazard ratios + Schoenfeld-residual PH test).
6. Model comparison: DeLong test of correlated ROC AUCs (final model vs a plain logit
   and vs the best single feature), on out-of-fold predictions.
7. Calibration: Hosmer-Lemeshow goodness-of-fit test on the LightGBM OOF probabilities.

All tests use TRAIN students only (labels are needed). Results -> outputs/econometrics.json.
"""
from __future__ import annotations

import json
import logging
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.proportion import proportions_ztest

from . import config
from .build_features import load_cached
from .survival import student_frame

log = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# --------------------------------------------------------------------------- design matrix
def driver_matrix(X: pd.DataFrame) -> pd.DataFrame:
    """Interpretable, scaled drivers (units chosen so odds ratios read naturally)."""
    D = pd.DataFrame(index=X.index)
    D["completion_per_10pts"] = X["own_completion"].fillna(0) / 10
    D["took_quiz"] = (X["quiz_n"] > 0).astype(float)
    D["active_last14d"] = (X["ev_last14"] > 0).astype(float)
    D["days_since_access_per_7d"] = X["own_days_since_access"].fillna(X["own_days_since_access"].median()) / 7
    D["autorenew"] = X["autorenew"].astype(float)
    D["payment_friction"] = (X["pay_bad_share"].fillna(0) > 0).astype(float)
    D["completed_renewals"] = X["n_ren_completed"].astype(float)
    D["plan_3m_or_6m"] = (X["duration_months"] > 1).astype(float)
    D["price_per_1000dzd"] = X["price_dzd"] / 1000
    D["online_first_payment"] = (X["first_channel"].astype(str) == "online").astype(float)
    D["mobile_app"] = X["device_type"].astype(str).isin(["android_app", "ios_app"]).astype(float)
    D["other_rooms"] = X["n_other_rooms"].astype(float)
    return D


def _logit_table(res, names: list[str]) -> list[dict]:  # noqa: ANN001
    ci = res.conf_int()
    out = []
    for n in names:
        out.append(dict(variable=n, coef=round(float(res.params[n]), 4), odds_ratio=round(float(np.exp(res.params[n])), 4),
                        or_ci_low=round(float(np.exp(ci.loc[n, 0])), 4), or_ci_high=round(float(np.exp(ci.loc[n, 1])), 4),
                        z=round(float(res.tvalues[n]), 3), p_value=float(res.pvalues[n]),
                        significant_5pct=bool(res.pvalues[n] < 0.05)))
    return out


def logit_drivers(X: pd.DataFrame, y: pd.Series) -> dict:
    D = sm.add_constant(driver_matrix(X))
    res = sm.Logit(y, D).fit(disp=0, cov_type="HC1")
    names = [c for c in D.columns if c != "const"]
    vif = [dict(variable=c, vif=round(float(variance_inflation_factor(D.values, i)), 3))
           for i, c in enumerate(D.columns) if c != "const"]
    return dict(n=int(len(y)), pseudo_r2_mcfadden=round(float(res.prsquared), 4),
                llr_stat=round(float(res.llr), 2), llr_df=int(res.df_model), llr_p_value=float(res.llr_pvalue),
                aic=round(float(res.aic), 1), coefficients=_logit_table(res, names), vif=vif,
                max_vif=max(v["vif"] for v in vif))


def interaction_test(X: pd.DataFrame, y: pd.Series) -> dict:
    """Quiz-takers: y ~ completion + score (+ completion x score). LR test of the interaction,
    plus the |completion - score| mismatch as an alternative specification."""
    m = X["quiz_score_mean"].notna()
    c = (X.loc[m, "own_completion"].fillna(0) / 100).rename("completion")
    s = X.loc[m, "quiz_score_mean"].rename("score")
    yy = y[m]
    base = sm.add_constant(pd.concat([c, s], axis=1))
    inter = base.assign(completion_x_score=c * s)
    mism = sm.add_constant(pd.concat([c, s, (c - s).abs().rename("mismatch_abs")], axis=1))
    r0 = sm.Logit(yy, base).fit(disp=0)
    r1 = sm.Logit(yy, inter).fit(disp=0)
    r2 = sm.Logit(yy, mism).fit(disp=0)
    lr = 2 * (r1.llf - r0.llf)
    lr2 = 2 * (r2.llf - r0.llf)
    return dict(
        n=int(m.sum()),
        interaction=dict(coef=round(float(r1.params["completion_x_score"]), 3),
                         p_value=float(r1.pvalues["completion_x_score"]), lr_stat=round(float(lr), 2),
                         lr_p_value=float(stats.chi2.sf(lr, 1)),
                         pseudo_r2_without=round(float(r0.prsquared), 4), pseudo_r2_with=round(float(r1.prsquared), 4)),
        mismatch=dict(coef=round(float(r2.params["mismatch_abs"]), 3), odds_ratio_per_0_1=round(float(np.exp(0.1 * r2.params["mismatch_abs"])), 4),
                      p_value=float(r2.pvalues["mismatch_abs"]), lr_stat=round(float(lr2), 2),
                      lr_p_value=float(stats.chi2.sf(lr2, 1)), pseudo_r2_with=round(float(r2.prsquared), 4)),
    )


# --------------------------------------------------------------------------- segment gaps
def gap_tests(X: pd.DataFrame, y: pd.Series) -> list[dict]:
    q = X["quiz_score_mean"]
    defs = {
        "Own-room completion (>= median)": X["own_completion"].fillna(0) >= X["own_completion"].median(),
        "Active in last 14 days": X["ev_last14"] > 0,
        "First 14 days activity (>= median)": X["ev_first14"] >= X["ev_first14"].median(),
        "At least 1 completed renewal": X["n_ren_completed"] >= 1,
        "Auto-renew on": X["autorenew"] == 1,
        "No failed/rejected payment": X["pay_bad_share"].fillna(0) == 0,
        "Uses another room": X["n_other_rooms"] >= 1,
        "Took a quiz": X["quiz_n"] > 0,
        "Joined a live session": X["ev_live_join"] > 0,
        "Online first payment": X["first_channel"].astype(str) == "online",
        "Mobile app user": X["device_type"].astype(str).isin(["android_app", "ios_app"]),
        "High scorer not stalled (vs stalled)": None,
    }
    rows = []
    for name, mask in defs.items():
        if mask is None:  # within high scorers only
            hs = q >= q.quantile(2 / 3)
            stalled = hs & (X["own_completion"].fillna(0) < X["own_completion"].quantile(1 / 3))
            a, b = y[hs & ~stalled], y[stalled]
        else:
            a, b = y[mask], y[~mask]
        z, p = proportions_ztest([a.sum(), b.sum()], [len(a), len(b)])
        rows.append(dict(segment=name, rate_yes=round(float(a.mean()), 4), rate_no=round(float(b.mean()), 4),
                         gap_pts=round(100 * float(a.mean() - b.mean()), 2), n_yes=int(len(a)), n_no=int(len(b)),
                         z=round(float(z), 3), p_value=float(p)))
    adj = multipletests([r["p_value"] for r in rows], method="holm")
    for r, padj, rej in zip(rows, adj[1], adj[0]):
        r["p_holm"] = float(padj)
        r["significant_5pct_holm"] = bool(rej)
    return rows


# --------------------------------------------------------------------------- survival tests
def logrank_tests(d: pd.DataFrame) -> list[dict]:
    out = []
    for seg in ["plan", "price_tier", "category", "first_channel", "device_type", "region", "autorenew"]:
        g = d[[seg, "duration", "event"]].dropna().copy()
        g[seg] = g[seg].astype(str)
        g = g[g[seg].map(g[seg].value_counts()).astype(int) >= 50]
        res = multivariate_logrank_test(g["duration"], g[seg].astype(str), g["event"])
        out.append(dict(segment=seg, groups=int(g[seg].nunique()), test_statistic=round(float(res.test_statistic), 3),
                        df=int(g[seg].nunique() - 1), p_value=float(res.p_value)))
    adj = multipletests([r["p_value"] for r in out], method="holm")
    for r, padj in zip(out, adj[1]):
        r["p_holm"] = float(padj)
        r["significant_5pct_holm"] = bool(padj < 0.05)
    return out


def cox_model(d: pd.DataFrame, X: pd.DataFrame) -> dict:
    df = pd.DataFrame({
        "duration": d["duration"], "event": d["event"],
        "plan_3m_or_6m": (d["duration_months"] > 1).astype(float),
        "price_per_1000dzd": d["price_dzd"] / 1000,
        "autorenew": d["autorenew"].astype(float),
        "online_first_payment": (d["first_channel"].astype(str) == "online").astype(float),
        "mobile_app": d["device_type"].astype(str).isin(["android_app", "ios_app"]).astype(float),
        "completion_per_10pts": X.loc[d.index, "own_completion"].fillna(0) / 10,
        "active_last14d": (X.loc[d.index, "ev_last14"] > 0).astype(float),
    })
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(df, "duration", "event")
    s = cph.summary
    rows = [dict(variable=i, hazard_ratio=round(float(s.loc[i, "exp(coef)"]), 4),
                 hr_ci_low=round(float(s.loc[i, "exp(coef) lower 95%"]), 4),
                 hr_ci_high=round(float(s.loc[i, "exp(coef) upper 95%"]), 4),
                 p_value=float(s.loc[i, "p"])) for i in s.index]
    ph = proportional_hazard_test(cph, df, time_transform="rank")
    ph_rows = [dict(variable=str(i if not isinstance(i, tuple) else i[0]), p_value=float(p))
               for i, p in zip(ph.summary.index, ph.summary["p"])]
    return dict(n=int(len(df)), concordance=round(float(cph.concordance_index_), 4), coefficients=rows,
                ph_test=ph_rows, note="Hazard ratio < 1: lower risk of leaving at each period. "
                                      "Covariates measured at the end of the observed history, so this is descriptive.")


# --------------------------------------------------------------------------- DeLong
def _midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N)
    out[J] = T
    return out


def delong_test(y: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> dict:
    """DeLong et al. (1988) test for two correlated ROC AUCs (fast version, Sun & Xu 2014)."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    preds = np.vstack([p1, p2])
    tx = np.array([_midrank(p[pos]) for p in preds])
    ty = np.array([_midrank(p[neg]) for p in preds])
    tz = np.array([_midrank(np.r_[p[pos], p[neg]]) for p in preds])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    z = diff / se
    return dict(auc_1=round(float(aucs[0]), 4), auc_2=round(float(aucs[1]), 4), diff=round(float(diff), 4),
                se=round(float(se), 5), z=round(float(z), 3), p_value=float(2 * stats.norm.sf(abs(z))),
                auc_1_ci95=[round(float(aucs[0] - 1.96 * np.sqrt(cov[0, 0])), 4), round(float(aucs[0] + 1.96 * np.sqrt(cov[0, 0])), 4)])


def model_comparison(X: pd.DataFrame, y: pd.Series) -> dict:
    oof = pd.read_csv(config.OUT_DIR / "oof.csv").set_index(config.ID).loc[X.index]
    D = driver_matrix(X)
    logit_oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=config.SEED).split(D, y):
        mdl = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        mdl.fit(D.iloc[a], y.iloc[a])
        logit_oof[b] = mdl.predict_proba(D.iloc[b])[:, 1]
    yy = y.to_numpy()
    single = X["own_completion"].fillna(0).to_numpy()
    return dict(
        final_vs_logit=delong_test(yy, oof["oof_final"].to_numpy(), logit_oof) | {"model_2": "logistic regression on 12 drivers (OOF)"},
        final_vs_single_feature=delong_test(yy, oof["oof_final"].to_numpy(), single) | {"model_2": "own-room completion alone"},
        logit_oof_auc=round(float(roc_auc_score(yy, logit_oof)), 4),
    )


# --------------------------------------------------------------------------- calibration
def hosmer_lemeshow(y: np.ndarray, p: np.ndarray, groups: int = 10) -> dict:
    df = pd.DataFrame({"y": y, "p": np.clip(p, 1e-6, 1 - 1e-6)})
    df["bin"] = pd.qcut(df["p"], groups, labels=False, duplicates="drop")
    g = df.groupby("bin").agg(obs=("y", "sum"), exp=("p", "sum"), n=("y", "size"))
    hl = float((((g["obs"] - g["exp"]) ** 2) / (g["exp"] * (1 - g["exp"] / g["n"]))).sum())
    dof = len(g) - 2
    table = [dict(decile=int(i) + 1, n=int(r.n), observed_rate=round(r.obs / r.n, 4), predicted_rate=round(r.exp / r.n, 4))
             for i, r in g.iterrows()]
    return dict(statistic=round(hl, 3), df=dof, p_value=float(stats.chi2.sf(hl, dof)), table=table,
                brier=round(float(np.mean((df["p"] - df["y"]) ** 2)), 4))


def main() -> dict:
    X, y, _ = load_cached()
    d = student_frame()
    tr = d[d["split"] == "train"]
    oof = pd.read_csv(config.OUT_DIR / "oof.csv").set_index(config.ID).loc[X.index]
    res = dict(
        logit=logit_drivers(X, y),
        interaction=interaction_test(X, y),
        gap_tests=gap_tests(X, y),
        logrank=logrank_tests(tr),
        cox=cox_model(tr, X),
        model_comparison=model_comparison(X, y),
        calibration=hosmer_lemeshow(y.to_numpy(), oof["oof_lgb"].to_numpy()),
    )
    (config.OUT_DIR / "econometrics.json").write_text(json.dumps(res, indent=2, default=float))
    lg, it, mc = res["logit"], res["interaction"], res["model_comparison"]
    log.info("logit pseudo-R2 %.3f, LR p=%.2e, max VIF %.2f", lg["pseudo_r2_mcfadden"], lg["llr_p_value"], lg["max_vif"])
    log.info("interaction completion x score: coef %.2f, LR p=%.2e", it["interaction"]["coef"], it["interaction"]["lr_p_value"])
    log.info("DeLong final vs logit: %.4f vs %.4f, p=%.2e", mc["final_vs_logit"]["auc_1"], mc["final_vs_logit"]["auc_2"],
             mc["final_vs_logit"]["p_value"])
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    r = main()
    pd.set_option("display.width", 200)
    print(pd.DataFrame(r["logit"]["coefficients"])[["variable", "odds_ratio", "or_ci_low", "or_ci_high", "p_value"]].to_string())
    print("VIF", {v["variable"]: v["vif"] for v in r["logit"]["vif"]})
    print(json.dumps(r["interaction"], indent=1))
    print(pd.DataFrame(r["gap_tests"])[["segment", "gap_pts", "p_value", "p_holm", "significant_5pct_holm"]].to_string())
    print(pd.DataFrame(r["logrank"]).to_string())
    print(pd.DataFrame(r["cox"]["coefficients"]).to_string(), "concordance", r["cox"]["concordance"])
    print(json.dumps(r["model_comparison"], indent=1))
    c = r["calibration"]
    print("HL", c["statistic"], c["df"], c["p_value"], "brier", c["brier"])
