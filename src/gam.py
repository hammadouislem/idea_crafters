"""Spline logistic regression (GAM-style) used as a diverse third model in the blend.

Why: the main signal is a smooth diagonal (renewal is high when own-room completion and
quiz score match). Trees approximate it with axis-aligned steps; additive cubic splines
on the mismatch features describe it smoothly, so the two models make different errors.
CV (5x3): GAM alone ~0.854 after tuning, rank-blend with the tree models +0.0015 (plateau w = 0.2-0.5).

Everything that learns from data (imputation medians, spline knots, scaling, coefficients)
is fitted inside the pipeline, i.e. inside each training fold only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, SplineTransformer, StandardScaler

# Optional 2D tensor-product spline on (completion, quiz score): models the "level match" diagonal directly
# instead of through gap features. Paired CV (5x3, seed 42): GAM alone 0.8553 -> 0.8561, full blend +0.0004 in all
# 3 repeats; fresh CV seeds 7 / 2026: blend +0.0003 / +0.0005. Plateau over knots 3-5 and C 0.01-0.1; adding more
# spline columns or a second tensor term did not help. Used by the v6 candidate (src/experiment_features.py).
TENSOR_PAIRS: list[tuple[str, str]] = [("own_completion", "quiz_score_mean")]
TENSOR_KNOTS = 4

SPLINE_COLS = ["cs_gap_mean", "cs_gap_own", "cs_signed_mean", "cs_product", "own_completion", "quiz_score_mean",
               "quiz_n", "ev_last14", "own_days_since_access", "ev_active_days_last30", "ev_live_join",
               "pay_bad_share", "own_watch_h_per_day", "ev_days_since_last"]
FLAG_COLS = ["autorenew"]
C_REG = 0.03
N_KNOTS = 4  # nested GridSearchCV (src/tune_gam.py): C=0.03, 4 knots -> 0.8543 vs 0.8519 for C=0.3, 6 knots


def _tensor_cols(j: int, a: str, b: str) -> list[str]:
    return [f"T{j}_{a}", f"T{j}_{b}"]


def gam_frame(X: pd.DataFrame, tensor: bool = False) -> pd.DataFrame:
    D = X[SPLINE_COLS + FLAG_COLS].astype(float).copy()
    D["took_quiz"] = (X["quiz_n"] > 0).astype(float)
    if tensor:  # separate copies, so the tensor block has its own imputer and knots
        for j, (a, b) in enumerate(TENSOR_PAIRS):
            D[_tensor_cols(j, a, b)] = X[[a, b]].astype(float).to_numpy()
    return D


def _outer_product(Z: np.ndarray) -> np.ndarray:
    """Row-wise outer product of the two features' spline bases = tensor-product spline basis."""
    h = Z.shape[1] // 2
    return np.einsum("ni,nj->nij", Z[:, :h], Z[:, h:]).reshape(len(Z), -1)


def _tensor_block() -> object:
    each = ColumnTransformer([(f"s{i}", SplineTransformer(n_knots=TENSOR_KNOTS, degree=3), [i]) for i in range(2)])
    return make_pipeline(SimpleImputer(strategy="median"), each, FunctionTransformer(_outer_product))


def make_gam(tensor: bool = False) -> object:
    spline = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                           ColumnTransformer([("s", SplineTransformer(n_knots=N_KNOTS, degree=3),
                                               list(range(len(SPLINE_COLS))))], remainder="passthrough"))
    parts = [("spl", spline, SPLINE_COLS)]
    if tensor:
        parts += [(f"t{j}", _tensor_block(), _tensor_cols(j, a, b)) for j, (a, b) in enumerate(TENSOR_PAIRS)]
    pre = ColumnTransformer(parts, remainder="passthrough")
    return make_pipeline(pre, StandardScaler(), LogisticRegression(C=C_REG, max_iter=4000))


def fit_predict_gam(Xa: pd.DataFrame, ya: pd.Series, Xb: pd.DataFrame, tensor: bool = False) -> np.ndarray:
    m = make_gam(tensor).fit(gam_frame(Xa, tensor), ya)
    return m.predict_proba(gam_frame(Xb, tensor))[:, 1]
