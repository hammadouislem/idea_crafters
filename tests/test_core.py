"""Unit tests for the leakage guard, dedupe, survival estimator and economics formulas."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import economics
from src.checks import assert_no_leakage, enforce_cutoff
from src.load import Split, dedupe_events
from src.survival import km_table, retention_curve


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz="UTC")


def _toy_split() -> Split:
    subs = pd.DataFrame({"subscription_id": [1], "user_id": [10], "starts_at": [_ts("2026-01-01")],
                         "expires_at": [_ts("2026-02-01")]})
    t = {
        "subscriptions": subs,
        "users": pd.DataFrame({"user_id": [10], "created_at": [_ts("2025-12-01")]}),
        "analytics_events": pd.DataFrame({"user_id": [10, 10], "created_at": [_ts("2026-01-15"), _ts("2026-02-01")]}),
        "quiz_attempts": pd.DataFrame({"user_id": [10], "started_at": [_ts("2026-01-10")],
                                       "completed_at": pd.Series([pd.NaT], dtype="datetime64[ns, UTC]")}),
        "student_room_progress": pd.DataFrame({"user_id": [10], "last_accessed_at": [_ts("2026-01-31")]}),
        "payments": pd.DataFrame({"subscription_id": [1], "paid_at": [_ts("2026-01-01")], "failed_at": pd.Series([pd.NaT], dtype="datetime64[ns, UTC]")}),
        "subscription_renewals": pd.DataFrame({"subscription_id": [1], "starts_at": [_ts("2026-03-01")],
                                               "paid_at": pd.Series([pd.NaT], dtype="datetime64[ns, UTC]")}),
    }
    return Split(name="toy", tables=t)


def test_cutoff_drops_rows_at_or_after_expiry() -> None:
    sp = _toy_split()
    rep = enforce_cutoff(sp)
    assert rep["analytics_events.created_at"] == 1  # event exactly AT expires_at is dropped
    assert rep["subscription_renewals.starts_at"] == 1
    assert len(sp["analytics_events"]) == 1
    assert_no_leakage(sp)


def test_dedupe_ignores_event_id() -> None:
    ev = pd.DataFrame({"event_id": [1, 2, 3], "user_id": [5, 5, 5], "event_type": ["view", "view", "search"],
                       "created_at": ["a", "a", "a"]})
    out, n = dedupe_events(ev)
    assert n == 1 and len(out) == 2


def test_km_matches_hand_computation() -> None:
    # 4 students: churn at 1, churn at 2, censored at 2, censored at 3
    tab = km_table(pd.Series([1, 2, 2, 3]), pd.Series([1, 1, 0, 0]))
    assert tab.loc[0, "retention"] == pytest.approx(3 / 4)
    assert tab.loc[1, "retention"] == pytest.approx(2 / 3)
    assert tab.loc[1, "survival"] == pytest.approx(0.5)


def test_expected_periods_constant_retention() -> None:
    r = 0.6
    E = economics.expected_periods([r], r, horizon=500)
    assert E == pytest.approx(1 / (1 - r), rel=1e-6)


def test_viability_rules_and_break_even() -> None:
    v = economics.evaluate(price=3500, ad_cost=2500, commission=0.25, online_share=0.0, r1=0.6,
                           exp_periods=1 / (1 - 0.6))
    assert v.net_take == pytest.approx(0.25)
    assert v.payback_2p == pytest.approx(0.25 * 3500 * 1.6)
    assert not v.pass_payback
    # break-even constant retention: c P / (1 - r*) = 3 A
    r_star = v.r_star_const
    E_star = 1 / (1 - r_star)
    assert 0.25 * 3500 * E_star == pytest.approx(3 * 2500)
    # min price for payback
    assert 0.25 * v.p_min_payback * 1.6 == pytest.approx(2500)


def test_card_fee_reduces_take() -> None:
    assert economics.net_take(0.25, 1.0) == pytest.approx(0.23)
    assert economics.net_take(0.25, 0.5) == pytest.approx(0.24)


def test_retention_curve_tail() -> None:
    tab = km_table(pd.Series(np.r_[np.ones(50), np.full(50, 2), np.full(100, 5)]),
                   pd.Series(np.r_[np.ones(100), np.zeros(100)]))
    cur = retention_curve(tab)
    assert cur["r1"] == pytest.approx(150 / 200)
    assert cur["expected_periods"] > 1


def test_bundle_max_conversion_drop_is_the_viability_boundary() -> None:
    from src.robustness import bundle_analysis
    surv = {"segments": {"plan": [{"value": "3m", "r1": 0.5, "expected_periods": 4.2}]}}
    res = bundle_analysis(surv, online=0.0, monthly=3500)
    row = next(g for g in res["grid"] if g["price"] == 9000)
    assert row["viable"]
    # ad cost per paying student grows as A / (1 - drop): at the max drop, one rule binds exactly
    a_eff = 2500 / (1 - row["max_conversion_drop"])
    v = economics.evaluate(9000, a_eff, 0.25, 0.0, 0.5, 4.2)
    assert min(v.payback_2p / a_eff, v.ltv_multiple / 3) == pytest.approx(1.0, abs=2e-3)


def test_delong_matches_sklearn_auc_and_detects_no_difference() -> None:
    from sklearn.metrics import roc_auc_score
    from src.econometrics import delong_test
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p1 = y * 0.6 + rng.normal(0, 0.5, 400)
    res = delong_test(y, p1, p1.copy())
    assert res["auc_1"] == pytest.approx(roc_auc_score(y, p1), abs=1e-4)
    assert res["diff"] == pytest.approx(0.0, abs=1e-9)


def test_hosmer_lemeshow_accepts_a_calibrated_model() -> None:
    from src.econometrics import hosmer_lemeshow
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 5000)
    y = (rng.uniform(size=5000) < p).astype(int)
    assert hosmer_lemeshow(y, p)["p_value"] > 0.01


def test_metric_suite_baselines() -> None:
    from src.evaluate import metric_suite
    y = np.array([0, 0, 0, 1, 1] * 40)
    const = np.full(len(y), y.mean())
    m = metric_suite(y, const)
    assert m["roc_auc"] == pytest.approx(0.5)
    assert m["brier_skill_score"] == pytest.approx(0.0, abs=1e-9)
    assert m["log_loss"] == pytest.approx(m["log_loss_baseline"], abs=1e-9)


def test_tensor_gam_basis_and_fit() -> None:
    """The tensor block is the row-wise outer product of two spline bases, and the tensor GAM fits/predicts with NaNs."""
    from src import gam
    Z = np.arange(12, dtype=float).reshape(2, 6)  # two features x 3 bases each
    out = gam._outer_product(Z)
    assert out.shape == (2, 9)
    assert np.allclose(out[1], np.outer(Z[1, :3], Z[1, 3:]).ravel())

    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({c: rng.random(n) for c in gam.SPLINE_COLS + gam.FLAG_COLS})
    X["quiz_n"] = rng.integers(0, 3, n)
    X.loc[:20, "quiz_score_mean"] = np.nan
    y = pd.Series((np.abs(X["own_completion"] - X["quiz_score_mean"].fillna(0.5)) < 0.3).astype(int))
    p = gam.fit_predict_gam(X, y, X, tensor=True)
    assert p.shape == (n,) and np.isfinite(p).all() and 0 <= p.min() and p.max() <= 1
    base_cols = gam.gam_frame(X).shape[1]
    assert gam.gam_frame(X, tensor=True).shape[1] == base_cols + 2 * len(gam.TENSOR_PAIRS)
