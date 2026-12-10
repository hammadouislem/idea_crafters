"""Tuning the spline-logit GAM and the blend weights, with unbiased estimates.

1. GAM: GridSearchCV over a small discrete space (C x n_knots, 20 combos, stratified
   5-fold inner CV), wrapped in an outer StratifiedKFold(5) via cross_val_score =
   nested CV. Compared on the SAME outer folds with the current GAM settings.
   Result on 2026-12-10 (vs the first settings C=0.3, 6 knots): tuned 0.8543 vs 0.8519, wins 4/5 -> adopted C=0.03, 4 knots.
2. Blend weights: the GAM weight is re-chosen on 4/5 of the out-of-fold predictions and
   scored on the remaining 1/5 (outer 5-fold), so the reported blend gain is not
   selected on the rows it is measured on.

    python -m src.tune_gam   -> outputs/tuning_gam.json
"""
from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from . import config
from .build_features import load_cached
from .gam import C_REG, N_KNOTS, gam_frame, make_gam
from .train import _rank_blend

log = logging.getLogger(__name__)
KNOTS_PATH = "columntransformer__spl__columntransformer__s__n_knots"
GRID = {"logisticregression__C": [0.03, 0.1, 0.3, 1.0, 3.0], KNOTS_PATH: [4, 6, 8, 10]}


def gam_nested(D: pd.DataFrame, y: pd.Series) -> dict:
    inner = StratifiedKFold(5, shuffle=True, random_state=1)
    outer = StratifiedKFold(5, shuffle=True, random_state=2)
    search = GridSearchCV(make_gam(), GRID, cv=inner, scoring="roc_auc", n_jobs=-1)
    nested = cross_val_score(search, D, y, cv=outer, scoring="roc_auc")
    fixed = cross_val_score(make_gam(), D, y, cv=outer, scoring="roc_auc")
    if np.isnan(nested).any() or np.isnan(fixed).any():
        raise ValueError("a fold scored nan")
    search.fit(D, y)  # non-nested search on all train: candidate parameters
    res = pd.DataFrame(search.cv_results_)
    top = res.sort_values("rank_test_score").head(5)[["params", "mean_test_score", "std_test_score"]]
    d = nested - fixed
    return dict(
        grid=GRID, nested_tuned=[round(float(v), 4) for v in nested], nested_fixed=[round(float(v), 4) for v in fixed],
        tuned_mean=round(float(nested.mean()), 4), tuned_std=round(float(nested.std()), 4),
        fixed_mean=round(float(fixed.mean()), 4), fixed_std=round(float(fixed.std()), 4),
        paired_diff_mean=round(float(d.mean()), 4), tuned_wins=int((d > 0).sum()),
        best_params_full=search.best_params_, best_score_full_optimistic=round(float(search.best_score_), 4),
        fixed_params={"C": C_REG, "n_knots": N_KNOTS},
        top5=[dict(params=r.params, auc=round(r.mean_test_score, 4), std=round(r.std_test_score, 4)) for r in top.itertuples()],
    )


def blend_weight_nested(y: pd.Series) -> dict | None:
    oof = pd.read_csv(config.OUT_DIR / "oof.csv").set_index(config.ID).loc[y.index]
    if "oof_gam" not in oof:
        return None
    m = json.loads((config.OUT_DIR / "metrics.json").read_text())
    w_cb = m.get("blend_weights", {}).get("catboost", 0.0)
    # tree blend is already the rank blend of LightGBM and CatBoost; recover it from oof_final is not possible,
    # so we test the GAM weight on top of the LightGBM OOF (CatBoost has weight <= 0.1)
    tree = oof["oof_lgb"].to_numpy()
    gam = oof["oof_gam"].to_numpy()
    yy = y.to_numpy()
    grid = np.round(np.arange(0, 0.61, 0.1), 1)
    rows = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=3).split(tree, yy):
        w = max(grid, key=lambda g: roc_auc_score(yy[a], _rank_blend(tree[a], gam[a], g)))
        rows.append(dict(w_chosen=float(w), auc_blend=round(roc_auc_score(yy[b], _rank_blend(tree[b], gam[b], w)), 4),
                         auc_trees_only=round(roc_auc_score(yy[b], tree[b]), 4)))
    d = np.array([r["auc_blend"] - r["auc_trees_only"] for r in rows])
    return dict(folds=rows, mean_gain=round(float(d.mean()), 4), gain_std=round(float(d.std(ddof=1)), 4),
                folds_improved=int((d > 0).sum()), catboost_weight=w_cb,
                note="weight chosen on 4/5 of OOF predictions, gain measured on the held-out 1/5")


def main() -> dict:
    X, y, _ = load_cached()
    res = dict(gam=gam_nested(gam_frame(X), y), blend=blend_weight_nested(y))
    g = res["gam"]
    res["decision_gam"] = ("adopt tuned GAM parameters" if g["paired_diff_mean"] > 0.001 and g["tuned_wins"] >= 4
                           else "keep current GAM parameters")
    (config.OUT_DIR / "tuning_gam.json").write_text(json.dumps(res, indent=2, default=str))
    log.info("GAM nested: tuned %.4f+/-%.4f vs fixed %.4f+/-%.4f (wins %d/5) | full-train best %s %.4f -> %s",
             g["tuned_mean"], g["tuned_std"], g["fixed_mean"], g["fixed_std"], g["tuned_wins"],
             g["best_params_full"], g["best_score_full_optimistic"], res["decision_gam"])
    if res["blend"]:
        b = res["blend"]
        log.info("blend weight nested: mean gain %+.4f +/- %.4f, improved %d/5 folds, weights %s",
                 b["mean_gain"], b["gain_std"], b["folds_improved"], [f["w_chosen"] for f in b["folds"]])
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
