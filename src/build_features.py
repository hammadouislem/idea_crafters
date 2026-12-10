"""Pipeline step: load -> leakage checks -> features -> cached parquet."""
from __future__ import annotations

import json
import logging

import pandas as pd

from . import checks, config, features
from .load import load_all

log = logging.getLogger(__name__)


def main() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    train, test = load_all()
    rep = checks.run(train, test)
    log.info("leakage report: %s", json.dumps(rep))
    # room popularity: number of first subscriptions per room across train+test
    # (label-free, so no target leakage)
    room_pop = pd.concat([train["subscriptions"], test["subscriptions"]])["room_id"].value_counts()
    X_tr = features.build(train, room_pop)
    X_te = features.build(test, room_pop)
    y = train.labels.set_index(config.ID).loc[X_tr.index, config.TARGET].astype(int)
    X_tr.to_pickle(config.CACHE_DIR / "X_train.pkl")
    X_te.to_pickle(config.CACHE_DIR / "X_test.pkl")
    y.to_pickle(config.CACHE_DIR / "y_train.pkl")
    log.info("features: train %s test %s", X_tr.shape, X_te.shape)
    return X_tr, y, X_te


def load_cached() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    p = config.CACHE_DIR
    if not (p / "X_train.pkl").exists():
        return main()
    return pd.read_pickle(p / "X_train.pkl"), pd.read_pickle(p / "y_train.pkl"), pd.read_pickle(p / "X_test.pkl")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    X, y, Xt = main()
    print(X.shape, Xt.shape, y.mean())
