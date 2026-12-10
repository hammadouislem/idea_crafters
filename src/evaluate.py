"""Model evaluation beyond a single ROC AUC (outputs/evaluation.json + figures).

1. Metric suite on out-of-fold (OOF) probabilities: ROC-AUC, PR-AUC (vs prevalence
   baseline), log loss, Brier and Brier skill score.
2. Confusion matrices at two thresholds fixed in advance (not optimised on the data
   we report): p >= 0.5, and "flag the 30% least likely to renew" (the targeting
   rule used by the re-engagement action).
3. Over/under-fitting: train vs validation AUC per fold (same CV procedure as train.py)
   and a learning curve (training-set size 10% -> 100%, stratified 5-fold).
4. Calibration: reliability curve; whether Platt / isotonic recalibration lowers the
   OOF Brier score, decided with the calibrator itself cross-validated on OOF
   predictions (never fitted on the rows it scores).
5. AUC by segment (quiz-takers, no quiz, missing progress row).

The submission is a rank blend (only ordering matters for AUC); probabilities used
in Part B and here come from the LightGBM OOF predictions.
"""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,  # noqa: E402
                             f1_score, log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from . import config, train  # noqa: E402
from .build_features import load_cached  # noqa: E402
from .export_web import ACCENT, ACCENT2, GRID, INK, MUTED, _save, _style  # noqa: E402

log = logging.getLogger(__name__)


def metric_suite(y: np.ndarray, p: np.ndarray) -> dict:
    prev = float(y.mean())
    brier = brier_score_loss(y, p)
    brier_ref = prev * (1 - prev)
    return dict(roc_auc=round(roc_auc_score(y, p), 4), pr_auc=round(average_precision_score(y, p), 4),
                pr_auc_baseline=round(prev, 4), log_loss=round(log_loss(y, p), 4),
                log_loss_baseline=round(log_loss(y, np.full_like(p, prev)), 4),
                brier=round(brier, 4), brier_baseline=round(brier_ref, 4),
                brier_skill_score=round(1 - brier / brier_ref, 4))


def threshold_report(y: np.ndarray, p: np.ndarray) -> list[dict]:
    rules = {"p >= 0.5": p >= 0.5,
             "flag 30% least likely to renew": p <= np.quantile(p, 0.30)}
    out = []
    for name, pred_flag in rules.items():
        if name.startswith("flag"):
            # positive class = "will NOT renew" (churn) for the targeting rule
            yt, yp = 1 - y, pred_flag.astype(int)
            target = "churn"
        else:
            yt, yp = y, pred_flag.astype(int)
            target = "renew"
        tn, fp, fn, tp = confusion_matrix(yt, yp).ravel()
        out.append(dict(rule=name, positive_class=target, tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                        precision=round(precision_score(yt, yp), 4), recall=round(recall_score(yt, yp), 4),
                        f1=round(f1_score(yt, yp), 4), flagged_share=round(float(yp.mean()), 4),
                        base_rate=round(float(yt.mean()), 4)))
    return out


def train_val_gap(X: pd.DataFrame, y: pd.Series) -> dict:
    """Same procedure as train.py (in-fold top-k + target encoding), 5 folds, 1 repeat."""
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    rows = []
    for i, (a, b) in enumerate(cv.split(X, y)):
        cols = train.select_top_k(X.iloc[a], y.iloc[a], train.feature_cols(X), train.FINAL_TOP_K, config.SEED + i)
        Xab = pd.concat([X.iloc[a], X.iloc[b]])
        p, _, _ = train.fit_predict_lgb(X.iloc[a], y.iloc[a], Xab, cols, True, config.SEED + i)
        p_tr, p_va = p[: len(a)], p[len(a):]
        rows.append(dict(fold=i, train_auc=round(roc_auc_score(y.iloc[a], p_tr), 4),
                         val_auc=round(roc_auc_score(y.iloc[b], p_va), 4)))
    tr, va = np.mean([r["train_auc"] for r in rows]), np.mean([r["val_auc"] for r in rows])
    return dict(folds=rows, train_mean=round(float(tr), 4), val_mean=round(float(va), 4), gap=round(float(tr - va), 4),
                note="train AUC uses the target encoding the training rows actually saw (nested OOF)")


def learning_curve(X: pd.DataFrame, y: pd.Series) -> dict:
    sizes = [0.1, 0.25, 0.5, 0.75, 1.0]
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    rng = np.random.default_rng(config.SEED)
    cols = train.feature_cols(X)
    res = {s: {"train": [], "val": []} for s in sizes}
    for i, (a, b) in enumerate(cv.split(X, y)):
        a = rng.permutation(a)  # shuffle so small prefixes are not single-class
        for s in sizes:
            sub = a[: max(int(s * len(a)), 100)]
            Xab = pd.concat([X.iloc[sub], X.iloc[b]])
            p, _, _ = train.fit_predict_lgb(X.iloc[sub], y.iloc[sub], Xab, cols, True, config.SEED + i)
            res[s]["train"].append(roc_auc_score(y.iloc[sub], p[: len(sub)]))
            res[s]["val"].append(roc_auc_score(y.iloc[b], p[len(sub):]))
    rows = [dict(train_size=int(s * len(X) * 0.8), train_auc=round(float(np.mean(v["train"])), 4),
                 val_auc=round(float(np.mean(v["val"])), 4), val_std=round(float(np.std(v["val"])), 4))
            for s, v in res.items()]
    return dict(points=rows)


def calibration(y: np.ndarray, p: np.ndarray) -> dict:
    frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
    # Recalibration decided on OOF data, with the calibrator itself cross-validated
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    platt, iso = np.zeros_like(p), np.zeros_like(p)
    for a, b in StratifiedKFold(5, shuffle=True, random_state=config.SEED).split(logit, y):
        platt[b] = LogisticRegression().fit(logit[a], y[a]).predict_proba(logit[b])[:, 1]
        iso[b] = IsotonicRegression(out_of_bounds="clip").fit(p[a], y[a]).predict(p[b])
    briers = {"raw": brier_score_loss(y, p), "platt": brier_score_loss(y, platt), "isotonic": brier_score_loss(y, iso)}
    best = min(briers, key=briers.get)
    return dict(curve=[dict(mean_predicted=round(float(m), 4), observed=round(float(f), 4)) for m, f in zip(mean_pred, frac)],
                brier={k: round(v, 5) for k, v in briers.items()}, best=best,
                decision=("keep raw probabilities" if best == "raw" or briers["raw"] - briers[best] < 0.0005
                          else f"apply {best} recalibration"))


def segment_auc(X: pd.DataFrame, y: pd.Series, p: np.ndarray) -> list[dict]:
    segs = {"took a quiz": X["quiz_n"] > 0, "no quiz": X["quiz_n"] == 0,
            "own progress row missing": X["own_progress_missing"] == 1,
            "1-month plan": X["duration_months"] == 1, "3/6-month plan": X["duration_months"] > 1}
    return [dict(segment=k, n=int(m.sum()), positive_rate=round(float(y[m].mean()), 4),
                 roc_auc=round(roc_auc_score(y[m], p[m.to_numpy()]), 4)) for k, m in segs.items()]


def figures(ev: dict) -> None:
    cal = pd.DataFrame(ev["calibration"]["curve"])
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], ls="--", color=GRID)
    ax.plot(cal["mean_predicted"], cal["observed"], marker="o", color=ACCENT, lw=2)
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed renewal rate")
    _style(ax)
    _save(fig, "calibration_curve")
    lc = pd.DataFrame(ev["learning_curve"]["points"])
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(lc["train_size"], lc["train_auc"], marker="o", color=MUTED, label="train")
    ax.plot(lc["train_size"], lc["val_auc"], marker="o", color=ACCENT, lw=2, label="validation")
    ax.fill_between(lc["train_size"], lc["val_auc"] - lc["val_std"], lc["val_auc"] + lc["val_std"], color=ACCENT, alpha=0.15)
    ax.set_xlabel("training students")
    ax.set_ylabel("ROC AUC")
    ax.legend(frameon=False)
    _style(ax)
    _save(fig, "learning_curve")
    t = next(r for r in ev["thresholds"] if r["rule"].startswith("flag"))
    cm = np.array([[t["tn"], t["fp"]], [t["fn"], t["tp"]]])
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cmn, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("c", ["#ffffff", ACCENT2]), vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cmn[i, j]:.0%}\n(n={cm[i, j]})", ha="center", va="center", color=INK)
    ax.set_xticks([0, 1], ["not flagged", "flagged"])
    ax.set_yticks([0, 1], ["renewed", "churned"])
    ax.set_title("Flag the 30% least likely to renew", fontsize=10, color=INK)
    ax.tick_params(colors=MUTED, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, "confusion_matrix")


def main() -> dict:
    X, y, _ = load_cached()
    oof = pd.read_csv(config.OUT_DIR / "oof.csv").set_index(config.ID).loc[X.index]
    p = oof["oof_lgb"].to_numpy()
    yy = y.to_numpy()
    ev = dict(metrics_lgb_oof=metric_suite(yy, p),
              roc_auc_final_blend=round(roc_auc_score(yy, oof["oof_final"]), 4),
              thresholds=threshold_report(yy, p),
              train_val_gap=train_val_gap(X, y),
              learning_curve=learning_curve(X, y),
              calibration=calibration(yy, p),
              segments=segment_auc(X, y, p))
    (config.OUT_DIR / "evaluation.json").write_text(json.dumps(ev, indent=2, default=float))
    figures(ev)
    m, g = ev["metrics_lgb_oof"], ev["train_val_gap"]
    log.info("ROC %.4f | PR %.4f (base %.2f) | logloss %.4f (base %.4f) | Brier skill %.3f",
             m["roc_auc"], m["pr_auc"], m["pr_auc_baseline"], m["log_loss"], m["log_loss_baseline"], m["brier_skill_score"])
    log.info("train %.4f vs val %.4f (gap %.4f) | calibration: %s %s", g["train_mean"], g["val_mean"], g["gap"],
             ev["calibration"]["brier"], ev["calibration"]["decision"])
    return ev


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    r = main()
    print(pd.DataFrame(r["thresholds"]).to_string())
    print(pd.DataFrame(r["learning_curve"]["points"]).to_string())
    print(pd.DataFrame(r["segments"]).to_string())
