"""Typed loading of the Tutorios tables.

* every timestamp is parsed as UTC
* analytics_events is de-duplicated on all columns except ``event_id``
* reference tables (rooms, plans, wilayas) are identical in train/ and test/
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import config

log = logging.getLogger(__name__)

DATE_COLS: dict[str, list[str]] = {
    "users": ["created_at"],
    "rooms": ["created_at"],
    "subscriptions": ["starts_at", "expires_at"],
    "subscription_renewals": ["starts_at", "expires_at", "paid_at"],
    "payments": ["paid_at", "failed_at"],
    "student_room_progress": ["last_accessed_at"],
    "quiz_attempts": ["started_at", "completed_at"],
    "analytics_events": ["created_at"],
}
TABLES = [
    "users", "rooms", "plans", "wilayas", "subscriptions", "subscription_renewals",
    "payments", "student_room_progress", "quiz_attempts", "analytics_events",
]


@dataclass
class Split:
    """All tables of one split (train or test)."""

    name: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    labels: pd.DataFrame | None = None
    log: dict[str, int] = field(default_factory=dict)

    def __getitem__(self, key: str) -> pd.DataFrame:
        return self.tables[key]


def _read(path: Path, table: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in DATE_COLS.get(table, []):
        df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


def dedupe_events(ev: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate events, ignoring the surrogate key ``event_id``."""
    cols = [c for c in ev.columns if c != "event_id"]
    out = ev.drop_duplicates(subset=cols, keep="first").reset_index(drop=True)
    return out, len(ev) - len(out)


def load_split(name: str) -> Split:
    """Load one split. ``name`` is 'train' or 'test'."""
    folder = config.TRAIN_DIR if name == "train" else config.TEST_DIR
    split = Split(name=name)
    for table in TABLES:
        path = folder / f"{table}.csv"
        if not path.exists():
            raise FileNotFoundError(f"missing {path}; unzip archive.zip into data/")
        split.tables[table] = _read(path, table)

    ev, n_dup = dedupe_events(split.tables["analytics_events"])
    split.tables["analytics_events"] = ev
    split.log["analytics_events_duplicates_dropped"] = n_dup
    log.info("[%s] dropped %d duplicate analytics events", name, n_dup)

    if name == "train":
        split.labels = pd.read_csv(folder / "train_labels.csv")
        subs = split.tables["subscriptions"]
        if len(split.labels) != len(subs) or set(split.labels[config.ID]) != set(subs[config.ID]):
            raise ValueError("train_labels and subscriptions do not cover the same subscriptions")
    return split


def load_all() -> tuple[Split, Split]:
    return load_split("train"), load_split("test")
