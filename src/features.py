"""Feature engineering, one function per family.

Every time feature is expressed relative to the student's own ``expires_at``
(days before expiry) or ``starts_at`` (first days of the subscription). No raw
absolute timestamp is used, except the expiry month / week (seasonality: the bac
exam is in June) which is known at prediction time.

All functions take a ``Split`` whose tables have already passed ``checks.run``
and return a frame indexed by ``subscription_id``.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .load import Split

log = logging.getLogger(__name__)
DAY = 86400.0
EVENT_TYPES = ["view", "video_start", "video_complete", "attachment_download",
               "quiz_start", "live_join", "search"]
CAT_COLS = ["category", "device_type", "region", "bac_stream", "country_code",
            "first_processor", "first_channel", "last_pay_status", "ocr_mode",
            "main_event_device", "status"]
ID_COLS = ["room_id", "teacher_id", "wilaya_id"]  # high cardinality: OOF / CatBoost only


def _days(a: pd.Series, b: pd.Series) -> pd.Series:
    """(a - b) in days, float."""
    return (a - b).dt.total_seconds() / DAY


def _base(split: Split) -> pd.DataFrame:
    s = split["subscriptions"].copy()
    s["tenure_days"] = _days(s["expires_at"], s["starts_at"])
    return s


def _subs_key(s: pd.DataFrame, df: pd.DataFrame, key: str = "user_id") -> pd.DataFrame:
    """Attach subscription_id, starts_at, expires_at, own room_id to a user-level table."""
    cols = ["subscription_id", "user_id", "starts_at", "expires_at", "tenure_days"]
    if key == "user_id":
        cols.append("room_id")
        out = df.merge(s[cols].rename(columns={"room_id": "own_room_id"}), on="user_id", how="inner")
    else:
        out = df.merge(s[cols], on="subscription_id", how="inner")
    return out


# --------------------------------------------------------------------------- 1. renewal intent
def renewal_features(split: Split, s: pd.DataFrame) -> pd.DataFrame:
    ren = split["subscription_renewals"].rename(columns={"starts_at": "r_start", "expires_at": "r_end"})
    r = _subs_key(s, ren, key="subscription_id")
    r["start_before_exp"] = _days(r["expires_at"], r["r_start"])
    comp = r[r["status"] == "completed"].copy()
    comp["early_days"] = _days(comp["r_start"], comp["paid_at"])  # >0: paid before the period started
    g = r.groupby("subscription_id")
    out = pd.DataFrame(index=s["subscription_id"])
    out["n_ren_completed"] = comp.groupby("subscription_id").size()
    out["n_ren_failed"] = r[r["status"] == "failed"].groupby("subscription_id").size()
    out["n_ren_pending"] = r[r["status"] == "pending"].groupby("subscription_id").size()
    out["n_ren_attempts"] = g.size()
    out["ren_early_days_mean"] = comp.groupby("subscription_id")["early_days"].mean()
    out["ren_early_days_last"] = comp.sort_values("paid_at").groupby("subscription_id")["early_days"].last()
    out["ren_last_paid_days_before_exp"] = _days(
        comp.groupby("subscription_id")["expires_at"].first(), comp.groupby("subscription_id")["paid_at"].max())
    nc = r[r["status"] != "completed"]
    out["ren_last_noncompleted_days_before_exp"] = nc.groupby("subscription_id")["start_before_exp"].min()
    out = out.fillna({c: 0 for c in ["n_ren_completed", "n_ren_failed", "n_ren_pending", "n_ren_attempts"]})
    out["ren_fail_share"] = out["n_ren_failed"] / out["n_ren_attempts"].replace(0, np.nan)
    return out


# --------------------------------------------------------------------------- 2. payments
def payment_features(split: Split, s: pd.DataFrame) -> pd.DataFrame:
    p = _subs_key(s, split["payments"], key="subscription_id")
    p["event_at"] = p["paid_at"].fillna(p["failed_at"])
    out = pd.DataFrame(index=s["subscription_id"])
    g = p.groupby("subscription_id")
    out["pay_n_attempts"] = g.size()
    for st in ["completed", "failed", "rejected", "pending"]:
        out[f"pay_n_{st}"] = p[p["status"] == st].groupby("subscription_id").size()
    out = out.fillna(0)
    out["pay_bad_share"] = (out["pay_n_failed"] + out["pay_n_rejected"]) / out["pay_n_attempts"].replace(0, np.nan)
    out["pay_attempts_per_completed"] = out["pay_n_attempts"] / out["pay_n_completed"].replace(0, np.nan)
    out["pay_online_share"] = g["channel"].apply(lambda c: (c == "online").mean())
    out["pay_n_processors"] = g["processor"].nunique()
    out["pay_ai_approved_share"] = p.assign(ai=(p["approved_by"] == "ai").astype(float)).groupby("subscription_id")["ai"].mean()
    first = p[p["payable_kind"] == "subscription"].sort_values("payment_id")
    # first successful payment of the first period
    fc = first[first["status"] == "completed"].groupby("subscription_id").first()
    out["first_processor"] = fc["processor"]
    out["first_channel"] = fc["channel"]
    out["first_pay_days_from_start"] = _days(fc["paid_at"], fc["starts_at"])
    out["first_period_attempts"] = first.groupby("subscription_id").size()
    ocr = p.dropna(subset=["ocr_confidence"]).groupby("subscription_id")["ocr_confidence"]
    out["ocr_mode"] = ocr.agg(lambda x: x.mode().iat[0])
    out["ocr_low_share"] = p.dropna(subset=["ocr_confidence"]).assign(
        low=lambda d: (d["ocr_confidence"] == "low").astype(float)).groupby("subscription_id")["low"].mean()
    last = p.dropna(subset=["event_at"]).sort_values("event_at").groupby("subscription_id").last()
    out["last_pay_status"] = last["status"]
    out["last_pay_days_before_exp"] = _days(last["expires_at"], last["event_at"])
    bad = p[p["status"].isin(["failed", "rejected"])]
    out["last_bad_pay_days_before_exp"] = _days(
        bad.groupby("subscription_id")["expires_at"].first(), bad.groupby("subscription_id")["event_at"].max())
    return out


# --------------------------------------------------------------------------- 3. engagement
def engagement_features(split: Split, s: pd.DataFrame) -> pd.DataFrame:
    ev = _subs_key(s, split["analytics_events"])
    ev["d_before_exp"] = _days(ev["expires_at"], ev["created_at"])
    ev["d_after_start"] = _days(ev["created_at"], ev["starts_at"])
    ev["own"] = ev["room_id"] == ev["own_room_id"]
    ev["other_room"] = ev["room_id"].notna() & ~ev["own"]
    ev["day"] = ev["created_at"].dt.floor("D")
    out = pd.DataFrame(index=s["subscription_id"])
    g = ev.groupby("subscription_id")
    out["ev_n"] = g.size()
    for w in (7, 14, 30):
        out[f"ev_last{w}"] = ev[ev["d_before_exp"] <= w].groupby("subscription_id").size()
    out["ev_first14"] = ev[(ev["d_after_start"] >= 0) & (ev["d_after_start"] <= 14)].groupby("subscription_id").size()
    out["ev_before_start"] = ev[ev["d_after_start"] < 0].groupby("subscription_id").size()
    cnt_cols = [c for c in out.columns]
    out[cnt_cols] = out[cnt_cols].fillna(0)
    out["ev_trend_14"] = (out["ev_last14"] + 1) / (out["ev_first14"] + 1)
    out["ev_last7_share"] = out["ev_last7"] / out["ev_n"].replace(0, np.nan)
    out["ev_days_since_last"] = g["d_before_exp"].min()
    out["ev_days_since_first"] = g["d_before_exp"].max()
    out["ev_active_days"] = g["day"].nunique()
    out["ev_active_days_last30"] = ev[ev["d_before_exp"] <= 30].groupby("subscription_id")["day"].nunique()
    out["ev_n_devices"] = g["device_type"].nunique()
    out["main_event_device"] = g["device_type"].agg(lambda x: x.mode().iat[0])
    out["ev_other_room_share"] = g["other_room"].mean()
    out["ev_other_room_last14"] = ev[ev["other_room"] & (ev["d_before_exp"] <= 14)].groupby("subscription_id").size()
    piv = ev.pivot_table(index="subscription_id", columns="event_type", values="user_id", aggfunc="size")
    piv = piv.reindex(columns=EVENT_TYPES)
    for c in EVENT_TYPES:
        out[f"ev_{c}"] = piv[c]
    piv14 = ev[ev["d_before_exp"] <= 14].pivot_table(index="subscription_id", columns="event_type",
                                                      values="user_id", aggfunc="size").reindex(columns=EVENT_TYPES)
    for c in ["video_start", "search", "live_join", "quiz_start"]:
        out[f"ev_{c}_last14"] = piv14[c]
    fill0 = [c for c in out.columns if c.startswith("ev_") and ("last" in c or c.replace("ev_", "") in EVENT_TYPES
                                                                or c in ("ev_active_days_last30", "ev_other_room_last14"))]
    fill0 = [c for c in fill0 if c != "ev_days_since_last"]
    out[fill0] = out[fill0].fillna(0)
    tenure = s.set_index("subscription_id")["tenure_days"]
    out["ev_per_day"] = out["ev_n"] / tenure
    out["ev_active_day_ratio"] = out["ev_active_days"] / tenure
    out["video_completion_ratio"] = (out["ev_video_complete"] + 1) / (out["ev_video_start"] + 1)
    out["search_share"] = out["ev_search"] / out["ev_n"].replace(0, np.nan)
    return out


# --------------------------------------------------------------------------- 4. learning
def learning_features(split: Split, s: pd.DataFrame) -> pd.DataFrame:
    pr = _subs_key(s, split["student_room_progress"])
    own = pr[pr["room_id"] == pr["own_room_id"]].set_index("subscription_id")
    out = pd.DataFrame(index=s["subscription_id"])
    tenure = s.set_index("subscription_id")["tenure_days"]
    out["own_progress_missing"] = (~out.index.isin(own.index)).astype(int)
    out["own_completion"] = own["completion_percentage"]
    out["own_completed_items"] = own["completed_items"]
    out["own_watch_hours"] = own["total_watch_time_seconds"] / 3600
    out["own_watch_h_per_day"] = out["own_watch_hours"] / tenure
    out["own_days_since_access"] = _days(own["expires_at"], own["last_accessed_at"])
    out["own_access_missing"] = own["last_accessed_at"].isna().reindex(out.index).astype(float)

    q = _subs_key(s, split["quiz_attempts"])
    q["own"] = q["room_id"] == q["own_room_id"]
    q["ratio"] = q["score"] / q["max_score"]
    q["d_before_exp"] = _days(q["expires_at"], q["started_at"])
    g = q.groupby("subscription_id")
    out["quiz_n"] = g.size()
    out["quiz_n_distinct"] = g["quiz_id"].nunique()
    out["quiz_score_mean"] = g["ratio"].mean()
    out["quiz_score_last"] = q.sort_values("started_at").dropna(subset=["ratio"]).groupby("subscription_id")["ratio"].last()
    out["quiz_retry_share"] = g["attempt_number"].apply(lambda a: (a > 1).mean())
    out["quiz_inprogress_share"] = g["status"].apply(lambda x: (x == "in_progress").mean())
    out["quiz_tab_switch_mean"] = g["tab_switch_count"].mean()
    out["quiz_time_min_median"] = g["total_time_ms"].median() / 60000
    out["quiz_days_since_last"] = g["d_before_exp"].min()
    out["quiz_last14"] = q[q["d_before_exp"] <= 14].groupby("subscription_id").size()
    out["quiz_other_room_n"] = q[~q["own"]].groupby("subscription_id").size()
    out[["quiz_n", "quiz_n_distinct", "quiz_last14", "quiz_other_room_n"]] = \
        out[["quiz_n", "quiz_n_distinct", "quiz_last14", "quiz_other_room_n"]].fillna(0)

    # completion-vs-score mismatch. EDA: renewal is high when completion and quiz score
    # "match" (low/low or high/high) and ~0 when they diverge -- a diagonal that
    # axis-aligned tree splits only approximate, so we give it explicitly.
    graded = q.dropna(subset=["ratio"])
    out["quiz_score_own"] = graded[graded["own"]].groupby("subscription_id")["ratio"].mean()
    out["quiz_score_first"] = graded[graded["attempt_number"] == 1].groupby("subscription_id")["ratio"].mean()
    out["quiz_score_max"] = graded.groupby("subscription_id")["ratio"].max()
    comp = out["own_completion"].fillna(0) / 100
    for src in ["quiz_score_mean", "quiz_score_last", "quiz_score_own", "quiz_score_first"]:
        sfx = src.replace("quiz_score_", "")
        out[f"cs_gap_{sfx}"] = (comp - out[src]).abs()
        out[f"cs_signed_{sfx}"] = comp - out[src]
    out["cs_product"] = comp * out["quiz_score_mean"]
    return out


# --------------------------------------------------------------------------- 5. cross-room
def crossroom_features(split: Split, s: pd.DataFrame) -> pd.DataFrame:
    pr = _subs_key(s, split["student_room_progress"])
    oth = pr[pr["room_id"] != pr["own_room_id"]].copy()
    oth["d_since"] = _days(oth["expires_at"], oth["last_accessed_at"])
    g = oth.groupby("subscription_id")
    out = pd.DataFrame(index=s["subscription_id"])
    out["n_other_rooms"] = g.size()
    out["other_max_completion"] = g["completion_percentage"].max()
    out["other_watch_hours"] = g["total_watch_time_seconds"].sum() / 3600
    out["other_days_since_access"] = g["d_since"].min()
    out["n_other_rooms"] = out["n_other_rooms"].fillna(0)
    out["other_watch_hours"] = out["other_watch_hours"].fillna(0)
    rooms = split["rooms"][["room_id", "teacher_id", "category"]]
    oth = oth.merge(rooms, on="room_id", how="left")
    own_t = s.merge(rooms, on="room_id")[["subscription_id", "teacher_id", "category"]]
    oth = oth.merge(own_t, on="subscription_id", suffixes=("", "_own"))
    out["other_same_teacher"] = oth.assign(x=oth["teacher_id"] == oth["teacher_id_own"]).groupby("subscription_id")["x"].sum()
    out["other_same_category"] = oth.assign(x=oth["category"] == oth["category_own"]).groupby("subscription_id")["x"].sum()
    out[["other_same_teacher", "other_same_category"]] = out[["other_same_teacher", "other_same_category"]].fillna(0)
    return out


# --------------------------------------------------------------------------- 6. context
def context_features(split: Split, s: pd.DataFrame, room_pop: pd.Series) -> pd.DataFrame:
    plans = split["plans"].drop(columns=["scope", "room_id"])  # scope is always 'full' in subscriptions
    rooms = split["rooms"].rename(columns={"created_at": "room_created_at"})
    users = split["users"].rename(columns={"created_at": "user_created_at", "device_type": "device_type"})
    d = (s.merge(plans, on="plan_id", how="left")
          .merge(rooms, on="room_id", how="left")
          .merge(users, on="user_id", how="left")
          .merge(split["wilayas"][["wilaya_id", "region"]], on="wilaya_id", how="left"))
    out = pd.DataFrame(index=d["subscription_id"])
    d = d.set_index("subscription_id")
    out["duration_months"] = d["duration_months"]
    out["price_dzd"] = d["price_dzd"]
    out["price_per_month"] = d["price_dzd"] / d["duration_months"]
    out["is_featured"] = d["is_featured"]
    out["autorenew"] = d["recurring_amount"].notna().astype(int)
    out["status"] = d["status"]
    out["tenure_days"] = d["tenure_days"]
    out["n_periods_paid"] = np.round(d["tenure_days"] / (30 * d["duration_months"]))
    out["exp_month"] = d["expires_at"].dt.month
    out["exp_weekofyear"] = d["expires_at"].dt.isocalendar().week.astype(int)
    out["start_month"] = d["starts_at"].dt.month
    for c in ["category", "n_items", "n_quizzes", "avg_rating", "n_reviews", "is_published"]:
        out[c] = d[c]
    out["rating_missing"] = d["avg_rating"].isna().astype(int)
    out["room_age_days"] = _days(d["starts_at"], d["room_created_at"])
    out["room_popularity"] = d["room_id"].map(room_pop)
    for c in ["device_type", "bac_stream", "country_code", "region", "email_verified", "has_phone"]:
        out[c] = d[c]
    out["wilaya_missing"] = d["wilaya_id"].isna().astype(int)
    out["bac_missing"] = d["bac_stream"].isna().astype(int)
    out["account_age_days"] = _days(d["starts_at"], d["user_created_at"])
    for c in ID_COLS:
        out[c] = d[c]
    teacher_rooms = split["rooms"].groupby("teacher_id").size()
    out["teacher_n_rooms"] = d["teacher_id"].map(teacher_rooms)
    return out


def build(split: Split, room_pop: pd.Series) -> pd.DataFrame:
    """Full feature matrix for one split, indexed by subscription_id."""
    s = _base(split)
    parts = [
        context_features(split, s, room_pop),
        renewal_features(split, s),
        payment_features(split, s),
        engagement_features(split, s),
        learning_features(split, s),
        crossroom_features(split, s),
    ]
    X = pd.concat(parts, axis=1)
    assert X.index.is_unique and len(X) == len(s)
    # account-level fill: students with zero events / payments
    for c in ["ev_n", "pay_n_attempts"]:
        X[c] = X[c].fillna(0)
    for c in CAT_COLS:
        if c in X:
            X[c] = X[c].astype("string").fillna("NA").astype("category")
    return X


FEATURE_GROUPS: dict[str, list[str]] = {}  # filled lazily by group_of()


def group_of(col: str) -> str:
    if col.startswith(("n_ren", "ren_")) or col in ("autorenew", "n_periods_paid", "status", "tenure_days"):
        return "renewal_intent"
    if col.startswith(("pay_", "first_p", "first_c", "ocr", "last_pay", "last_bad")):
        return "payments"
    if col.startswith(("ev_", "main_event", "video_", "search_")):
        return "engagement"
    if col.startswith(("own_", "quiz_", "cs_")):
        return "learning"
    if col.startswith(("other_", "n_other")):
        return "cross_room"
    return "context"
