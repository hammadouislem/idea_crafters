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
from sklearn.preprocessing import SplineTransformer, StandardScaler

SPLINE_COLS = ["cs_gap_mean", "cs_gap_own", "cs_signed_mean", "cs_product", "own_completion", "quiz_score_mean",
               "quiz_n", "ev_last14", "own_days_since_access", "ev_active_days_last30", "ev_live_join",
               "pay_bad_share", "own_watch_h_per_day", "ev_days_since_last"]
FLAG_COLS = ["autorenew"]
C_REG = 0.03
N_KNOTS = 4  # nested GridSearchCV (src/tune_gam.py): C=0.03, 4 knots -> 0.8543 vs 0.8519 for C=0.3, 6 knots


def gam_frame(X: pd.DataFrame) -> pd.DataFrame:
    D = X[SPLINE_COLS + FLAG_COLS].astype(float).copy()
    D["took_quiz"] = (X["quiz_n"] > 0).astype(float)
    return D


def make_gam() -> object:
    spline = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                           ColumnTransformer([("s", SplineTransformer(n_knots=N_KNOTS, degree=3),
                                               list(range(len(SPLINE_COLS))))], remainder="passthrough"))
    pre = ColumnTransformer([("spl", spline, SPLINE_COLS)], remainder="passthrough")
    return make_pipeline(pre, StandardScaler(), LogisticRegression(C=C_REG, max_iter=3000))


def fit_predict_gam(Xa: pd.DataFrame, ya: pd.Series, Xb: pd.DataFrame) -> np.ndarray:
    m = make_gam().fit(gam_frame(Xa), ya)
    return m.predict_proba(gam_frame(Xb))[:, 1]
