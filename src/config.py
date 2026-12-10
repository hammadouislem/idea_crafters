"""Central configuration: paths, seeds, CV settings and Part B business assumptions."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TRAIN_DIR = DATA_DIR / "train"
TEST_DIR = DATA_DIR / "test"
SAMPLE_SUBMISSION = DATA_DIR / "sample_submission.csv"

OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
CACHE_DIR = OUT_DIR / "cache"
WEB_DATA_DIR = ROOT / "web" / "public" / "data"
SLIDE_ASSETS = ROOT / "slides" / "assets"

TARGET = "renewed_within_30d"
ID = "subscription_id"

# ---- reproducibility / validation -------------------------------------------------
SEED = 42
N_FOLDS = 5
N_REPEATS = 3

# ---- Part B business assumptions (from the challenge brief, identical for all teams) --
AD_COST_BASE = 2500.0            # DZD per paying student
AD_COST_RANGE = (1500.0, 4000.0)
COMMISSION_BASE = 0.25           # platform share on marketplace students
COMMISSION_RANGE = (0.20, 0.30)
COMMISSION_TEACHER_BROUGHT = 0.10
CARD_FEE = 0.02                  # on online payments only, paid by the platform
LTV_MULTIPLE = 3.0               # lifetime platform share >= 3 x ad cost
PAYBACK_PERIODS = 2              # ad cost earned back within first 2 paid periods
AD_RETENTION_DISCOUNTS = (0.0, 0.2, 0.3)  # stress test for ad-acquired students
MAX_PERIODS = 60                 # horizon for E[periods] when retention is constant

for _d in (OUT_DIR, FIG_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)
