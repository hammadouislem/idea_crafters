"""Feature experiments for the leaderboard push: label-free candidate families vs the current features.

Every candidate is computed from features only (train + test pooled, no labels), so it adds no target leakage.
All runs use the same RepeatedStratifiedKFold (5 x 3, seed 42), the same LightGBM params and in-fold target
encoding as train.py, and are compared fold-by-fold against the baseline (paired), because the fold-to-fold std
(~0.015) is much larger than the gains we are looking for.

    python -m src.experiment_features            -> outputs/experiment_features.json
    python -m src.experiment_features --submit   -> outputs/variants/submission_v5_pace_rankgap.csv

Results (LightGBM, paired vs baseline): pace +0.0006 and rank-scale mismatch +0.0006 on the 5x3 CV. Re-checked
together on two fresh CV seeds (5x4 each): +0.0005 (15/20 folds) and +0.0012 (18/20). Peer-relative (room/subject)
and stall interactions: no gain. Round 2 on top of pace+rankgap (rank gaps on other score versions, within-subject
rank gap, rank gap x inactivity, watch-hours gap): all within -0.0003..0, so the feature space looks saturated.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from . import config, train
from .build_features import load_cached

log = logging.getLogger(__name__)


def _pct_in(df: pd.DataFrame, col: str, by: str) -> pd.Series:
    return df.groupby(by)[col].rank(pct=True)


def add_candidates(X: pd.DataFrame, Xt: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Return X, Xt with candidate columns and the column list of each family."""
    a = pd.concat([X, Xt], keys=["tr", "te"])
    comp = a["own_completion"].fillna(0) / 100
    score = a["quiz_score_mean"]
    fam: dict[str, list[str]] = {}

    # A. peer-relative progress: the student vs others in the same room / subject (label-free)
    a["room_comp_mean"] = comp.groupby(a["room_id"]).transform("mean")
    a["room_score_mean"] = score.groupby(a["room_id"]).transform("mean")
    a["comp_vs_room"] = comp - a["room_comp_mean"]
    a["score_vs_room"] = score - a["room_score_mean"]
    a["comp_rank_room"] = comp.groupby(a["room_id"]).rank(pct=True)
    a["comp_vs_cat"] = comp - comp.groupby(a["category"]).transform("mean")
    a["access_vs_room"] = a["own_days_since_access"] - a["own_days_since_access"].groupby(a["room_id"]).transform("median")
    fam["peer"] = ["room_comp_mean", "room_score_mean", "comp_vs_room", "score_vs_room", "comp_rank_room",
                   "comp_vs_cat", "access_vs_room"]

    # B. mismatch on a rank scale: "level" of completion vs "level" of score as percentiles
    rc, rs = comp.rank(pct=True), score.rank(pct=True)
    a["rk_gap"] = (rc - rs).abs()
    a["rk_signed"] = rc - rs
    a["rk_gap_room"] = (comp.groupby(a["room_id"]).rank(pct=True) - score.groupby(a["room_id"]).rank(pct=True)).abs()
    fam["rankgap"] = ["rk_gap", "rk_signed", "rk_gap_room"]

    # C. pace: progress relative to time and money spent
    a["comp_per_period"] = comp / a["n_periods_paid"].clip(lower=1)
    a["comp_per_tenure"] = comp / (a["tenure_days"].clip(lower=1) / 30)
    a["items_left"] = a["n_items"] - a["own_completed_items"]
    fam["pace"] = ["comp_per_period", "comp_per_tenure", "items_left"]

    # D. stalled-and-silent interaction: mismatch x inactivity
    a["gap_x_silent"] = a["cs_gap_mean"] * np.log1p(a["own_days_since_access"].fillna(60))
    a["prod_x_recent"] = a["cs_product"] * np.log1p(a["ev_last14"])
    fam["stall"] = ["gap_x_silent", "prod_x_recent"]

    return a.loc["tr"], a.loc["te"], fam


def cv_lgb(X: pd.DataFrame, y: pd.Series, cols: list[str], n_repeats: int = config.N_REPEATS) -> np.ndarray:
    rskf = RepeatedStratifiedKFold(n_splits=config.N_FOLDS, n_repeats=n_repeats, random_state=config.SEED)
    aucs = []
    for i, (a, b) in enumerate(rskf.split(X, y)):
        p, _, _ = train.fit_predict_lgb(X.iloc[a], y.iloc[a], X.iloc[b], cols, True, config.SEED + i)
        aucs.append(roc_auc_score(y.iloc[b], p))
    return np.array(aucs)


def main() -> dict:
    t0 = time.time()
    X, y, Xt = load_cached()
    X2, _, fam = add_candidates(X, Xt)
    base_cols = train.feature_cols(X)
    base = cv_lgb(X2, y, base_cols)
    res = {"baseline": {"auc": round(base.mean(), 4), "std": round(base.std(), 4), "n_features": len(base_cols)}}
    log.info("baseline %.4f +/- %.4f", base.mean(), base.std())
    runs = {k: v for k, v in fam.items()}
    runs["all_candidates"] = sum(fam.values(), [])
    for name, extra in runs.items():
        a = cv_lgb(X2, y, base_cols + extra)
        d = a - base
        res[name] = {"auc": round(a.mean(), 4), "delta": round(d.mean(), 4), "delta_se": round(d.std(ddof=1) / np.sqrt(len(d)), 4),
                     "folds_better": f"{int((d > 0).sum())}/{len(d)}", "features": extra}
        log.info("%-15s %.4f  delta %+.4f (se %.4f, better in %s folds)", name, a.mean(), d.mean(),
                 res[name]["delta_se"], res[name]["folds_better"])
    res["runtime_s"] = round(time.time() - t0, 1)
    (config.OUT_DIR / "experiment_features.json").write_text(json.dumps(res, indent=2))
    return res


V5_FAMILIES = ("pace", "rankgap")


VARIANT_FILES = {"v5": "submission_v5_pace_rankgap.csv", "v6": "submission_v6_tensor_gam.csv"}


def make_submission(variant: str = "v5") -> pd.DataFrame:
    """Final recipe of train.py (top-80 selected on the full train set, LightGBM x5 + CatBoost w=0.1,
    GAM w=0.5 rank blend) with the pace and rank-gap features added.
    v5: current GAM.  v6: GAM with the (completion x quiz score) tensor-product spline (src/gam.py)."""
    from .gam import fit_predict_gam
    if variant not in VARIANT_FILES:
        raise ValueError(f"unknown variant {variant!r}")
    X, y, Xt = load_cached()
    X2, Xt2, fam = add_candidates(X, Xt)
    cols = list(X.columns) + [c for f in V5_FAMILIES for c in fam[f]]
    X2, Xt2 = X2[cols], Xt2[cols]
    trees, _, _ = train._fit_full_trees(X2, y, Xt2, True, 0.1, 5)
    w_gam = json.loads((config.OUT_DIR / "metrics.json").read_text()).get("blend_weights", {}).get("gam", 0.0)
    gam_p = fit_predict_gam(X, y, Xt, tensor=(variant == "v6"))
    p = train._rank_blend(trees, gam_p, w_gam) if w_gam else trees
    sub = pd.read_csv(config.OUT_DIR / "submission.csv")
    id_col, target = sub.columns[:2]
    out = pd.DataFrame({id_col: Xt.index, target: p}).set_index(id_col).loc[sub[id_col]].reset_index()
    if len(out) != len(sub) or out[target].isna().any():
        raise ValueError(f"{variant} submission does not align with submission.csv")
    path = config.OUT_DIR / "variants" / VARIANT_FILES[variant]
    out.to_csv(path, index=False)
    log.info("wrote %s", path)
    return out


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", choices=sorted(VARIANT_FILES), help="build this submission variant instead of running the experiments")
    args = ap.parse_args()
    make_submission(args.submit) if args.submit else main()
