"""Time-leakage guard.

Every table must only contain information dated strictly before the student's
``subscriptions.expires_at`` (the prediction instant). Rows that violate this are
dropped and logged; the counts are written to ``outputs/leakage_report.json``.

Pending / failed renewal attempts and payments that are dated before expiry are
kept on purpose: they exist at prediction time in production.
"""
from __future__ import annotations

import json
import logging

import pandas as pd

from . import config
from .load import Split

log = logging.getLogger(__name__)

# table -> (join key to subscriptions, timestamp columns that must be < expires_at)
TIME_COLS: dict[str, tuple[str, list[str]]] = {
    "analytics_events": ("user_id", ["created_at"]),
    "quiz_attempts": ("user_id", ["started_at", "completed_at"]),
    "student_room_progress": ("user_id", ["last_accessed_at"]),
    "payments": ("subscription_id", ["paid_at", "failed_at"]),
    # renewal rows: the period START and payment must precede expiry; the period
    # END of the last completed renewal equals expires_at by construction.
    "subscription_renewals": ("subscription_id", ["starts_at", "paid_at"]),
}


def enforce_cutoff(split: Split) -> dict[str, int]:
    """Drop rows dated at/after expires_at. Returns {table.col: n_dropped}."""
    subs = split["subscriptions"]
    report: dict[str, int] = {}
    for table, (key, cols) in TIME_COLS.items():
        df = split.tables[table]
        cutoff = df[key].map(subs.set_index(key)["expires_at"])
        if cutoff.isna().any():
            raise ValueError(f"{table}: {int(cutoff.isna().sum())} rows have no subscription")
        bad = pd.Series(False, index=df.index)
        for col in cols:
            viol = df[col].notna() & (df[col] >= cutoff)
            report[f"{table}.{col}"] = int(viol.sum())
            bad |= viol
        if bad.any():
            log.warning("[%s] %s: dropping %d rows dated >= expires_at", split.name, table, int(bad.sum()))
            split.tables[table] = df.loc[~bad].reset_index(drop=True)
    # users must exist before the subscription starts
    u = subs.merge(split["users"][["user_id", "created_at"]], on="user_id", how="left")
    report["users.created_after_start"] = int((u["created_at"] > u["starts_at"]).sum())
    return report


def assert_no_leakage(split: Split) -> None:
    """Hard assert used in the pipeline after ``enforce_cutoff``."""
    subs = split["subscriptions"]
    for table, (key, cols) in TIME_COLS.items():
        df = split.tables[table]
        cutoff = df[key].map(subs.set_index(key)["expires_at"])
        for col in cols:
            n = int((df[col].notna() & (df[col] >= cutoff)).sum())
            assert n == 0, f"leakage: {table}.{col} has {n} rows >= expires_at"


def run(train: Split, test: Split) -> dict:
    rep = {
        "train": {**enforce_cutoff(train), **train.log},
        "test": {**enforce_cutoff(test), **test.log},
    }
    assert_no_leakage(train)
    assert_no_leakage(test)
    (config.OUT_DIR / "leakage_report.json").write_text(json.dumps(rep, indent=2))
    return rep
