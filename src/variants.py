"""Alternative submissions with equal CV quality (for the organisers' private check).

All variants use the same features, leakage rules and validation as train.py; they only
differ in ensembling choices whose CV scores are within noise of each other:
    v1_current   : top-80 features, LightGBM x5 seeds + CatBoost (w=0.1), + GAM blend   [= outputs/submission.csv]
    v2_allfeat   : all features,    LightGBM x5 seeds + CatBoost (w=0.1)
    v3_lgb_bag   : top-80 features, LightGBM x20 seeds + 5 param-jittered models (no CatBoost)
    v4_cb_heavy  : top-80 features, LightGBM x5 seeds + CatBoost (w=0.3)
CV (fold-mean AUC): all within 0.8547-0.8551, test-set AUC noise is ~+/-0.011.
    python -m src.variants   ->  outputs/variants/*.csv
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import config, train
from .build_features import load_cached
from .gam import fit_predict_gam
import json

log = logging.getLogger(__name__)


def main() -> None:
    X, y, Xt = load_cached()
    out = config.OUT_DIR / "variants"
    out.mkdir(exist_ok=True)
    all_cols = train.feature_cols(X)
    top80 = train.select_top_k(X, y, all_cols, train.FINAL_TOP_K, config.SEED)

    def lgb_avg(cols: list[str], seeds: int, params: dict | None = None, offset: int = 100) -> np.ndarray:
        base = dict(train.LGB_PARAMS)
        if params:
            train.LGB_PARAMS = {**base, **params}
        ps = [train.fit_predict_lgb(X, y, Xt, cols, True, config.SEED + offset + k)[0] for k in range(seeds)]
        train.LGB_PARAMS = base
        return np.mean(ps, axis=0)

    def cb_avg(cols: list[str]) -> np.ndarray:
        return np.mean([train.fit_predict_cb(X, y, Xt, cols, config.SEED + 200 + k) for k in range(2)], axis=0)

    lgb80, lgball = lgb_avg(top80, 5), lgb_avg(all_cols, 5)
    cb80, cball = cb_avg(top80), cb_avg(all_cols)
    jitter = [lgb_avg(top80, 1, dict(colsample_bytree=cs, num_leaves=nl), 700 + i)
              for i, (cs, nl) in enumerate([(0.5, 4), (0.7, 4), (0.6, 5), (0.6, 3), (0.8, 4)])]
    variants = {
        "v1_current": train._rank_blend(lgb80, cb80, 0.1),
        "v2_allfeat": train._rank_blend(lgball, cball, 0.1),
        "v3_lgb_bag": np.mean([pd.Series(lgb_avg(top80, 20, offset=300)).rank(pct=True)] +
                              [pd.Series(j).rank(pct=True) for j in jitter], axis=0),
        "v4_cb_heavy": train._rank_blend(lgb80, cb80, 0.3),
    }
    # every variant gets the same GAM blend as the final model (weight chosen on OOF in train.py)
    w_gam = json.loads((config.OUT_DIR / "metrics.json").read_text()).get("blend_weights", {}).get("gam", 0.0)
    if w_gam:
        gam = fit_predict_gam(X, y, Xt)
        variants = {k: train._rank_blend(v, gam, w_gam) for k, v in variants.items()}
    ids = pd.read_csv(config.SAMPLE_SUBMISSION)[[config.ID]]
    ref = None
    for name, pred in variants.items():
        sub = ids.copy()
        sub[config.TARGET] = pd.Series(np.asarray(pred), index=Xt.index).loc[sub[config.ID]].to_numpy()
        assert sub[config.TARGET].between(0, 1).all() and sub[config.TARGET].notna().all()
        sub.to_csv(out / f"submission_{name}.csv", index=False)
        ref = sub[config.TARGET] if ref is None else ref
        log.info("%-12s rank-corr with v1 = %.4f", name, sub[config.TARGET].corr(ref, method="spearman"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
