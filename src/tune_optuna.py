"""Bayesian hyper-parameter search (Optuna) with NESTED cross-validation.

Why nested: our first sweep (src/tune.py) scored candidates on the same folds we then
reported, so its best score is optimistically biased. Here:
  * outer loop  : StratifiedKFold(5, seed 7) - folds never seen by the search
  * inner search: Optuna TPE (seeded) + MedianPruner, 3-fold stratified CV, running mean
                  reported after every fold so bad trials are pruned
  * evaluation  : on each outer test fold we score (a) the Optuna-tuned config and
                  (b) the current hand-picked config, both with the FULL procedure
                  (in-fold top-80 selection + in-fold target encoding)
The paired outer-fold comparison tells us whether the tuning procedure actually helps.
A final study on all of train gives the candidate parameters (adopted only if (a) >= (b)).

    python -m src.tune_optuna       -> outputs/tuning_optuna.json
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from . import config, train
from .build_features import load_cached

log = logging.getLogger(__name__)
N_TRIALS_NESTED = 40
N_TRIALS_FINAL = 60


def _space(trial: optuna.Trial) -> dict:
    return dict(
        num_leaves=trial.suggest_int("num_leaves", 2, 16),
        learning_rate=trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
        n_estimators=trial.suggest_int("n_estimators", 150, 1500, step=50),
        min_child_samples=trial.suggest_int("min_child_samples", 10, 120),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
        subsample=trial.suggest_float("subsample", 0.5, 1.0),
        reg_lambda=trial.suggest_float("reg_lambda", 0.1, 30, log=True),
    )


def _fit_predict(Xa: pd.DataFrame, ya: pd.Series, Xb: pd.DataFrame, params: dict, cols: list[str],
                 seed: int) -> np.ndarray:
    base = dict(train.LGB_PARAMS)
    train.LGB_PARAMS = {**base, **params}
    try:
        p, _, _ = train.fit_predict_lgb(Xa, ya, Xb, cols, True, seed)
    finally:
        train.LGB_PARAMS = base
    return p


def search(X: pd.DataFrame, y: pd.Series, n_trials: int, n_inner: int, seed: int) -> optuna.Study:
    cols = train.feature_cols(X)
    inner = StratifiedKFold(n_inner, shuffle=True, random_state=seed)
    splits = list(inner.split(X, y))

    def objective(trial: optuna.Trial) -> float:
        params = _space(trial)
        scores = []
        for step, (a, b) in enumerate(splits):
            p = _fit_predict(X.iloc[a], y.iloc[a], X.iloc[b], params, cols, seed + step)
            scores.append(roc_auc_score(y.iloc[b], p))
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=1))
    # seed the search with the current hand-picked configuration
    study.enqueue_trial({k: v for k, v in train.LGB_PARAMS.items() if k in
                         ("num_leaves", "learning_rate", "n_estimators", "min_child_samples",
                          "colsample_bytree", "subsample", "reg_lambda")})
    study.optimize(objective, n_trials=n_trials)
    return study


def _full_procedure(Xa: pd.DataFrame, ya: pd.Series, Xb: pd.DataFrame, params: dict, seed: int) -> np.ndarray:
    cols = train.select_top_k(Xa, ya, train.feature_cols(Xa), train.FINAL_TOP_K, seed)
    return _fit_predict(Xa, ya, Xb, params, cols, seed)


def nested(X: pd.DataFrame, y: pd.Series) -> dict:
    outer = StratifiedKFold(5, shuffle=True, random_state=7)
    current = {k: train.LGB_PARAMS[k] for k in ("num_leaves", "learning_rate", "n_estimators", "min_child_samples",
                                               "colsample_bytree", "subsample", "reg_lambda")}
    rows = []
    for i, (a, b) in enumerate(outer.split(X, y)):
        t = time.time()
        st = search(X.iloc[a], y.iloc[a], N_TRIALS_NESTED, 3, config.SEED + 10 * i)
        tuned = roc_auc_score(y.iloc[b], _full_procedure(X.iloc[a], y.iloc[a], X.iloc[b], st.best_params, config.SEED + i))
        cur = roc_auc_score(y.iloc[b], _full_procedure(X.iloc[a], y.iloc[a], X.iloc[b], current, config.SEED + i))
        n_pruned = sum(tr.state == optuna.trial.TrialState.PRUNED for tr in st.trials)
        rows.append(dict(outer_fold=i, inner_best=round(st.best_value, 4), outer_tuned=round(tuned, 4),
                         outer_current=round(cur, 4), best_params=st.best_params, pruned=n_pruned))
        log.info("outer %d: inner best %.4f | outer tuned %.4f vs current %.4f | pruned %d/%d | %.0fs",
                 i, st.best_value, tuned, cur, n_pruned, len(st.trials), time.time() - t)
    d = np.array([r["outer_tuned"] - r["outer_current"] for r in rows])
    return dict(
        folds=rows,
        tuned_mean=round(float(np.mean([r["outer_tuned"] for r in rows])), 4),
        tuned_std=round(float(np.std([r["outer_tuned"] for r in rows])), 4),
        current_mean=round(float(np.mean([r["outer_current"] for r in rows])), 4),
        current_std=round(float(np.std([r["outer_current"] for r in rows])), 4),
        inner_best_mean=round(float(np.mean([r["inner_best"] for r in rows])), 4),
        paired_diff_mean=round(float(d.mean()), 4), paired_diff_std=round(float(d.std(ddof=1)), 4),
        tuned_wins=int((d > 0).sum()),
    )


def main() -> dict:
    X, y, _ = load_cached()
    t0 = time.time()
    res = dict(nested=nested(X, y))
    final = search(X, y, N_TRIALS_FINAL, 5, config.SEED)
    res["final_search"] = dict(best_params=final.best_params, best_inner_cv=round(final.best_value, 4),
                               n_trials=len(final.trials),
                               pruned=sum(tr.state == optuna.trial.TrialState.PRUNED for tr in final.trials),
                               current_params_inner_cv=round(final.trials[0].value, 4))
    n = res["nested"]
    res["decision"] = ("adopt Optuna parameters" if n["paired_diff_mean"] > 0 and n["tuned_wins"] >= 4
                       else "keep current parameters (tuning does not beat them on outer folds)")
    res["runtime_s"] = round(time.time() - t0, 1)
    (config.OUT_DIR / "tuning_optuna.json").write_text(json.dumps(res, indent=2, default=float))
    log.info("nested: tuned %.4f+/-%.4f vs current %.4f+/-%.4f (inner best %.4f = optimism %.4f) -> %s",
             n["tuned_mean"], n["tuned_std"], n["current_mean"], n["current_std"], n["inner_best_mean"],
             n["inner_best_mean"] - n["tuned_mean"], res["decision"])
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "nested"}, indent=1))
