"""Small, documented LightGBM hyper-parameter sweep (2 CV repeats per setting).

Not part of `make all` (the chosen values are hard-coded in train.LGB_PARAMS); run it
to reproduce the choice:  python -m src.tune

Result on 2026-12-10 (fold-mean AUC, 5 folds x 2 repeats, with the cs_* features):
    num_leaves 31 -> 0.846 | 15 -> 0.850 | 7 -> 0.853 | 5 -> 0.853 | 4 -> 0.855 | 3 -> 0.854
    learning-rate / rounds / colsample / min_child_samples variations: within +/- 0.002
Shallow trees win: the remaining signal is low-order (completion x quiz score, recent
activity). We take 4 leaves, the centre of the 3-7 plateau, not the single best run.
"""
from __future__ import annotations

import json
import logging

from . import config, train
from .build_features import load_cached

GRID: dict[str, dict] = {
    "leaves15_base": dict(num_leaves=15),
    "leaves31": dict(num_leaves=31, min_child_samples=25),
    "leaves7": dict(num_leaves=7),
    "leaves5_900": dict(num_leaves=5, n_estimators=900),
    "leaves4": dict(num_leaves=4),
    "leaves3_1500": dict(num_leaves=3, n_estimators=1500),
    "leaves4_lr01_1500": dict(num_leaves=4, learning_rate=0.01, n_estimators=1500),
    "leaves4_col0.8": dict(num_leaves=4, colsample_bytree=0.8),
    "leaves4_mcs60": dict(num_leaves=4, min_child_samples=60),
}


def main(n_repeats: int = 2) -> dict:
    X, y, _ = load_cached()
    base = dict(train.LGB_PARAMS)
    out = {}
    for name, upd in GRID.items():
        train.LGB_PARAMS = {**base, **upd}
        r = train.cross_validate(X, y, train.ModelSpec(name), "lgb", n_repeats=n_repeats)
        out[name] = dict(params=upd, auc_mean=round(r["auc_mean"], 4), auc_std=round(r["auc_std"], 4),
                         oof_auc_per_repeat=r["oof_auc_per_repeat"])
    train.LGB_PARAMS = base
    (config.OUT_DIR / "tuning.json").write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for k, v in main().items():
        print(f"{k:22s} {v['auc_mean']:.4f} +/- {v['auc_std']:.4f}  {v['oof_auc_per_repeat']}")
