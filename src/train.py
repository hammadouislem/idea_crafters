"""Model training: repeated stratified CV, OOF AUC, full fit, submission.

Validation: RepeatedStratifiedKFold(5 folds x 3 repeats, fixed seed). With 4.5k
rows the AUC noise between folds is ~0.015, so we report mean +/- std and do not
chase gains below that.

High-cardinality ids (room_id, teacher_id, wilaya_id) are target-encoded strictly
inside each training fold (nested 5-fold OOF for the fold's own rows), so no
validation label ever reaches its own encoding.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from . import config
from .build_features import load_cached
from .features import CAT_COLS, ID_COLS, group_of
from .gam import fit_predict_gam

log = logging.getLogger(__name__)

LGB_PARAMS: dict = dict(
    objective="binary", learning_rate=0.02, n_estimators=600, num_leaves=4,  # sweep: 3-7 leaves plateau at 0.853-0.855, 15 -> 0.850, 31 -> 0.846
    min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
    reg_lambda=5.0, min_split_gain=0.0, verbose=-1, random_state=config.SEED,
    max_cat_to_onehot=8, cat_smooth=30, cat_l2=10,
)
CB_PARAMS: dict = dict(
    iterations=1200, learning_rate=0.03, depth=4, l2_leaf_reg=6, random_seed=config.SEED,
    verbose=0, allow_writing_files=False, thread_count=-1,
)
TE_SMOOTH = 30.0
# In-fold feature selection (mentor request: fewer variables). Sweep, LightGBM, 5x2 CV:
# all 125 -> 0.8546 | top 80 -> 0.8548 | 50 -> 0.8542 | 35 -> 0.8536 | 15 -> 0.8527.
# 80 keeps the score with 36% fewer features; 15 keeps 99.8% of it (reported as a compact model).
FINAL_TOP_K = 80
COMPACT_TOP_K = 15


# --------------------------------------------------------------------------- target encoding
def _te_map(keys: pd.Series, y: pd.Series, prior: float) -> pd.Series:
    st = y.groupby(keys).agg(["sum", "count"])
    return (st["sum"] + TE_SMOOTH * prior) / (st["count"] + TE_SMOOTH)


def target_encode(X_fit: pd.DataFrame, y_fit: pd.Series, X_apply: pd.DataFrame,
                  cols: list[str], seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """OOF encoding for X_fit (inner 5-fold) and full-fit encoding for X_apply."""
    prior = float(y_fit.mean())
    fit_enc = pd.DataFrame(index=X_fit.index)
    app_enc = pd.DataFrame(index=X_apply.index)
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    for c in cols:
        oof = pd.Series(prior, index=X_fit.index, dtype=float)
        for a, b in inner.split(X_fit, y_fit):
            m = _te_map(X_fit[c].iloc[a], y_fit.iloc[a], prior)
            oof.iloc[b] = X_fit[c].iloc[b].map(m).fillna(prior).to_numpy()
        fit_enc[f"te_{c}"] = oof
        app_enc[f"te_{c}"] = X_apply[c].map(_te_map(X_fit[c], y_fit, prior)).fillna(prior)
    return fit_enc, app_enc


# --------------------------------------------------------------------------- models
@dataclass
class ModelSpec:
    name: str
    drop_groups: tuple[str, ...] = ()
    use_te: bool = True
    top_k: int | None = None  # keep the k most important features, chosen INSIDE each training fold


def feature_cols(X: pd.DataFrame, drop_groups: tuple[str, ...] = ()) -> list[str]:
    return [c for c in X.columns if c not in ID_COLS and group_of(c) not in drop_groups]


def fit_predict_lgb(Xa: pd.DataFrame, ya: pd.Series, Xb: pd.DataFrame, cols: list[str],
                    use_te: bool, seed: int) -> tuple[np.ndarray, lgb.LGBMClassifier, list[str]]:
    A, B = Xa[cols].copy(), Xb[cols].copy()
    if use_te:
        ea, eb = target_encode(Xa, ya, Xb, ID_COLS, seed)
        A, B = A.join(ea), B.join(eb)
    m = lgb.LGBMClassifier(**{**LGB_PARAMS, "random_state": seed})
    m.fit(A, ya)
    return m.predict_proba(B)[:, 1], m, list(A.columns)


def select_top_k(Xa: pd.DataFrame, ya: pd.Series, cols: list[str], k: int, seed: int) -> list[str]:
    """Rank features by LightGBM gain on the TRAINING part only and keep the top k.

    Called inside every CV fold, so the held-out students never influence which
    features are kept (selecting on the full train set would leak and inflate CV).
    Gain is averaged over 3 seeds to stabilise the ranking.
    """
    gain = pd.Series(0.0, index=cols)
    for j in range(3):
        m = lgb.LGBMClassifier(**{**LGB_PARAMS, "random_state": seed + 1000 * (j + 1), "importance_type": "gain"})
        m.fit(Xa[cols], ya)
        gain += pd.Series(m.feature_importances_, index=cols)
    return gain.sort_values(ascending=False).index[:k].tolist()


def _cb_frame(X: pd.DataFrame, cols: list[str]) -> tuple[pd.DataFrame, list[str]]:
    D = X[cols + ID_COLS].copy()
    cats = [c for c in D.columns if c in CAT_COLS or c in ID_COLS]
    for c in cats:  # CatBoost needs str categories; pandas 3 keeps NaN through astype(str)
        D[c] = D[c].astype(object).where(D[c].notna(), "NA").astype(str)
    return D, cats


def fit_predict_cb(Xa: pd.DataFrame, ya: pd.Series, Xb: pd.DataFrame, cols: list[str],
                   seed: int) -> np.ndarray:
    A, cats = _cb_frame(Xa, cols)
    B, _ = _cb_frame(Xb, cols)
    m = CatBoostClassifier(**{**CB_PARAMS, "random_seed": seed}, cat_features=cats)
    m.fit(A, ya)
    return m.predict_proba(B)[:, 1]


# --------------------------------------------------------------------------- CV
def cross_validate(X: pd.DataFrame, y: pd.Series, spec: ModelSpec, model: str = "lgb",
                   n_repeats: int = config.N_REPEATS) -> dict:
    cols = feature_cols(X, spec.drop_groups)
    rskf = RepeatedStratifiedKFold(n_splits=config.N_FOLDS, n_repeats=n_repeats, random_state=config.SEED)
    oof = np.zeros((n_repeats, len(X)))
    fold_auc: list[float] = []
    for i, (a, b) in enumerate(rskf.split(X, y)):
        rep = i // config.N_FOLDS
        seed = config.SEED + i
        fcols = select_top_k(X.iloc[a], y.iloc[a], cols, spec.top_k, seed) if (spec.top_k and model != "gam") else cols
        if model == "lgb":
            p, _, _ = fit_predict_lgb(X.iloc[a], y.iloc[a], X.iloc[b], fcols, spec.use_te, seed)
        elif model == "gam":
            p = fit_predict_gam(X.iloc[a], y.iloc[a], X.iloc[b])
        else:
            p = fit_predict_cb(X.iloc[a], y.iloc[a], X.iloc[b], fcols, seed)
        oof[rep, b] = p
        fold_auc.append(roc_auc_score(y.iloc[b], p))
    rep_auc = [roc_auc_score(y, oof[r]) for r in range(n_repeats)]
    res = dict(name=spec.name, model=model, n_features=spec.top_k or len(cols),
               fold_auc=[round(a, 4) for a in fold_auc],
               auc_mean=float(np.mean(fold_auc)), auc_std=float(np.std(fold_auc)),
               oof_auc_per_repeat=[round(a, 4) for a in rep_auc],
               oof=oof.mean(axis=0))
    log.info("%-28s %s AUC %.4f +/- %.4f (OOF per repeat %s)", spec.name, model,
             res["auc_mean"], res["auc_std"], res["oof_auc_per_repeat"])
    return res


def fit_full_and_predict(X: pd.DataFrame, y: pd.Series, Xt: pd.DataFrame, use_cb: bool,
                         w_cb: float, w_gam: float = 0.0, n_seeds: int = 5) -> tuple[np.ndarray, lgb.LGBMClassifier, list[str]]:
    tree, model, used = _fit_full_trees(X, y, Xt, use_cb, w_cb, n_seeds)
    if w_gam == 0:
        return tree, model, used
    return _rank_blend(tree, fit_predict_gam(X, y, Xt), w_gam), model, used


def _fit_full_trees(X: pd.DataFrame, y: pd.Series, Xt: pd.DataFrame, use_cb: bool,
                    w_cb: float, n_seeds: int) -> tuple[np.ndarray, lgb.LGBMClassifier, list[str]]:
    cols = select_top_k(X, y, feature_cols(X), FINAL_TOP_K, config.SEED) if FINAL_TOP_K else feature_cols(X)
    preds, model, used = [], None, []
    for k in range(n_seeds):
        p, model, used = fit_predict_lgb(X, y, Xt, cols, True, config.SEED + 100 + k)
        preds.append(p)
    p_lgb = np.mean(preds, axis=0)
    if not use_cb or w_cb == 0:
        return p_lgb, model, used
    p_cb = np.mean([fit_predict_cb(X, y, Xt, cols, config.SEED + 200 + k) for k in range(2)], axis=0)
    return _rank_blend(p_lgb, p_cb, w_cb), model, used


def _rank_blend(a: np.ndarray, b: np.ndarray, w_b: float) -> np.ndarray:
    ra = pd.Series(a).rank(pct=True).to_numpy()
    rb = pd.Series(b).rank(pct=True).to_numpy()
    return (1 - w_b) * ra + w_b * rb


def main(fast: bool = False, use_cb: bool = True, ablation: bool = True) -> dict:
    t0 = time.time()
    X, y, Xt = load_cached()
    n_rep = 1 if fast else config.N_REPEATS
    base = cross_validate(X, y, ModelSpec("lgb_full", top_k=FINAL_TOP_K), "lgb", n_rep)
    results = {"lgb_full": base}

    w_cb, blend_auc = 0.0, roc_auc_score(y, base["oof"])
    if use_cb:
        cb = cross_validate(X, y, ModelSpec("catboost_full", top_k=FINAL_TOP_K), "cb", n_rep)
        results["catboost_full"] = cb
        grid = np.round(np.arange(0, 1.01, 0.1), 1)
        scores = {w: roc_auc_score(y, _rank_blend(base["oof"], cb["oof"], w)) for w in grid}
        w_cb = float(max(scores, key=scores.get))
        blend_auc = scores[w_cb]
        log.info("blend weight CatBoost=%.1f -> OOF AUC %.4f (lgb %.4f, cb %.4f)", w_cb, blend_auc,
                 scores[0.0], scores[1.0])

    # third, structurally different model: spline logistic regression (src/gam.py)
    gam = cross_validate(X, y, ModelSpec("gam_spline_logit"), "gam", n_rep)
    results["gam_spline_logit"] = gam
    tree_oof = _rank_blend(base["oof"], results["catboost_full"]["oof"], w_cb) if use_cb else base["oof"]
    g_grid = np.round(np.arange(0, 0.61, 0.1), 1)
    g_scores = {w: roc_auc_score(y, _rank_blend(tree_oof, gam["oof"], w)) for w in g_grid}
    w_gam = float(max(g_scores, key=g_scores.get))
    blend_auc = g_scores[w_gam]
    log.info("blend weight GAM=%.1f -> OOF AUC %.4f (trees %.4f, gam %.4f) grid %s", w_gam, blend_auc,
             g_scores[0.0], roc_auc_score(y, gam["oof"]), {k: round(v, 4) for k, v in g_scores.items()})

    if ablation:
        for g in ["renewal_intent", "payments", "engagement", "learning", "cross_room", "context"]:
            results[f"lgb_minus_{g}"] = cross_validate(X, y, ModelSpec(f"lgb_minus_{g}", (g,)), "lgb", n_rep)
        results["lgb_no_target_encoding"] = cross_validate(X, y, ModelSpec("lgb_no_te", use_te=False), "lgb", n_rep)
        results["lgb_all_features"] = cross_validate(X, y, ModelSpec("lgb_all_features"), "lgb", n_rep)
        results["lgb_compact_top15"] = cross_validate(X, y, ModelSpec("lgb_compact_top15", top_k=COMPACT_TOP_K), "lgb", n_rep)

    pred, model, used = fit_full_and_predict(X, y, Xt, use_cb, w_cb, w_gam)
    sub = pd.read_csv(config.SAMPLE_SUBMISSION)[[config.ID]]
    sub[config.TARGET] = pd.Series(pred, index=Xt.index).loc[sub[config.ID]].to_numpy()
    assert sub[config.TARGET].between(0, 1).all() and sub[config.TARGET].notna().all()
    sub.to_csv(config.OUT_DIR / "submission.csv", index=False)

    oof_final = _rank_blend(tree_oof, gam["oof"], w_gam)
    pd.DataFrame({config.ID: X.index, "y": y.to_numpy(), "oof_lgb": base["oof"], "oof_gam": gam["oof"],
                  "oof_final": oof_final}).to_csv(config.OUT_DIR / "oof.csv", index=False)
    model.booster_.save_model(str(config.CACHE_DIR / "lgb_full.txt"))
    pd.Series(used).to_csv(config.CACHE_DIR / "lgb_full_columns.csv", index=False)

    metrics = {
        "cv": f"RepeatedStratifiedKFold({config.N_FOLDS} folds x {n_rep} repeats, seed {config.SEED})",
        "final_model": (f"rank blend of [LightGBM (5 seeds) + CatBoost, w_cb={w_cb}] and spline-logit GAM, w_gam={w_gam}"
                        if use_cb else f"LightGBM (5 seeds) + spline-logit GAM, w_gam={w_gam}"),
        "blend_weights": {"catboost": w_cb, "gam": w_gam, "gam_grid_oof_auc": {str(k): round(v, 4) for k, v in g_scores.items()}},
        "final_oof_auc": round(float(blend_auc), 4),
        "models": {k: {kk: vv for kk, vv in v.items() if kk != "oof"} for k, v in results.items()},
        "lgb_params": LGB_PARAMS, "cb_params": CB_PARAMS, "target_encoding_smoothing": TE_SMOOTH,
        "feature_selection": {"final_top_k": FINAL_TOP_K, "compact_top_k": COMPACT_TOP_K,
                              "n_features_available": len(feature_cols(X)), "selected_features": used},
        "n_train": int(len(X)), "n_test": int(len(Xt)), "positive_rate": round(float(y.mean()), 4),
        "runtime_s": round(time.time() - t0, 1),
    }
    (config.OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    log.info("wrote submission.csv, oof.csv, metrics.json in %.0fs", time.time() - t0)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="1 CV repeat")
    ap.add_argument("--no-cb", action="store_true")
    ap.add_argument("--no-ablation", action="store_true")
    a = ap.parse_args()
    main(fast=a.fast, use_cb=not a.no_cb, ablation=not a.no_ablation)
