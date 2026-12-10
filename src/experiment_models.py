"""Model-diversity experiment: OOF predictions of several model families on the SAME folds, then blends.

Feature set: v5 (all current features + pace + rank-gap from experiment_features). All encoders, imputers,
scalers and target encodings are fitted inside each training fold. Blends are rank averages; weights are
picked on the OOF of repeats 1-2 and reported on repeat 3 as well, so weight selection does not flatter the score.

    python -m src.experiment_models   -> outputs/experiment_models.json, outputs/cache/oof_models.pkl
"""
from __future__ import annotations

import itertools
import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer

from . import config, train
from .build_features import load_cached
from .experiment_features import V5_FAMILIES, add_candidates
from .features import CAT_COLS, ID_COLS
from .gam import fit_predict_gam

log = logging.getLogger(__name__)


def v5_frames() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, list[str], list[str]]:
    X, y, Xt = load_cached()
    X2, Xt2, fam = add_candidates(X, Xt)
    v5_cols = train.feature_cols(X) + [c for f in V5_FAMILIES for c in fam[f]]
    return X2, y, Xt2, train.feature_cols(X), v5_cols


def _numeric(Xa: pd.DataFrame, ya: pd.Series, Xb: pd.DataFrame, cols: list[str], seed: int
             ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Numeric matrix for sklearn models: in-fold target encoding of ids and categoricals, NaN -> fold median + flag."""
    cats = [c for c in cols if c in CAT_COLS]
    num = [c for c in cols if c not in cats]
    ea, eb = train.target_encode(Xa, ya, Xb, ID_COLS + cats, seed)
    A, B = Xa[num].astype(float).join(ea), Xb[num].astype(float).join(eb)
    nan_cols = [c for c in A.columns if A[c].isna().any()]
    for c in nan_cols:
        A[c + "_na"], B[c + "_na"] = A[c].isna().astype(float), B[c].isna().astype(float)
    med = A.median()
    return A.fillna(med).fillna(0), B.fillna(med).fillna(0)


def fit_predict_et(Xa, ya, Xb, cols, seed) -> np.ndarray:
    A, B = _numeric(Xa, ya, Xb, cols, seed)
    m = ExtraTreesClassifier(n_estimators=600, min_samples_leaf=15, max_features=0.3, n_jobs=-1, random_state=seed)
    return m.fit(A, ya).predict_proba(B)[:, 1]


def fit_predict_lr(Xa, ya, Xb, cols, seed) -> np.ndarray:
    A, B = _numeric(Xa, ya, Xb, cols, seed)
    m = make_pipeline(QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=seed),
                      LogisticRegression(C=0.05, max_iter=3000))
    return m.fit(A, ya).predict_proba(B)[:, 1]


def rank(p: np.ndarray) -> np.ndarray:
    return pd.Series(p).rank(pct=True).to_numpy()


def main() -> dict:
    t0 = time.time()
    X, y, _, base_cols, v5_cols = v5_frames()
    rskf = RepeatedStratifiedKFold(n_splits=config.N_FOLDS, n_repeats=config.N_REPEATS, random_state=config.SEED)
    names = ["lgb_base", "lgb_v5", "cb_v5", "gam", "et_v5", "lr_v5"]
    oof = {n: np.zeros((config.N_REPEATS, len(X))) for n in names}
    for i, (a, b) in enumerate(rskf.split(X, y)):
        r, s = i // config.N_FOLDS, config.SEED + i
        Xa, ya, Xb = X.iloc[a], y.iloc[a], X.iloc[b]
        oof["lgb_base"][r, b] = train.fit_predict_lgb(Xa, ya, Xb, base_cols, True, s)[0]
        oof["lgb_v5"][r, b] = train.fit_predict_lgb(Xa, ya, Xb, v5_cols, True, s)[0]
        oof["cb_v5"][r, b] = train.fit_predict_cb(Xa, ya, Xb, v5_cols, s)
        oof["gam"][r, b] = fit_predict_gam(Xa, ya, Xb)
        oof["et_v5"][r, b] = fit_predict_et(Xa, ya, Xb, v5_cols, s)
        oof["lr_v5"][r, b] = fit_predict_lr(Xa, ya, Xb, v5_cols, s)
        log.info("fold %d/%d done (%.0fs)", i + 1, config.N_FOLDS * config.N_REPEATS, time.time() - t0)
    pd.to_pickle(oof, config.CACHE_DIR / "oof_models.pkl")

    def auc(pred_by_rep) -> list[float]:
        return [round(roc_auc_score(y, pred_by_rep[r]), 4) for r in range(config.N_REPEATS)]

    res: dict = {"single": {n: auc(oof[n]) for n in names}}
    R = {n: np.array([rank(oof[n][r]) for r in range(config.N_REPEATS)]) for n in names}

    def blend(w: dict[str, float]) -> np.ndarray:
        return sum(v * R[k] for k, v in w.items()) / sum(w.values())

    # current recipe on each feature set: trees = lgb + 0.1 cb, then 0.5 GAM (weights from train.py)
    res["current_recipe_base_feats"] = auc(blend({"lgb_base": 0.45, "cb_v5": 0.05, "gam": 0.5}))
    res["current_recipe_v5"] = auc(blend({"lgb_v5": 0.45, "cb_v5": 0.05, "gam": 0.5}))
    # weight search on repeats 0-1, report all repeats
    grid = [0, 0.1, 0.2, 0.3, 0.5]
    best, best_s = None, -1.0
    for wc, wg, we, wl in itertools.product(grid, [0.3, 0.5, 0.7], grid, grid):
        w = {"lgb_v5": 1.0, "cb_v5": wc, "gam": wg, "et_v5": we, "lr_v5": wl}
        p = blend(w)
        s = np.mean([roc_auc_score(y, p[r]) for r in (0, 1)])
        if s > best_s:
            best, best_s = w, s
    res["searched_blend"] = {"weights": best, "auc_per_repeat": auc(blend(best)),
                             "note": "weights chosen on repeats 1-2; repeat 3 is the honest check"}
    res["runtime_s"] = round(time.time() - t0, 1)
    (config.OUT_DIR / "experiment_models.json").write_text(json.dumps(res, indent=2))
    log.info(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
