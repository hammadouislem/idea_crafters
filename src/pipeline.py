"""End-to-end pipeline (same as `make all`):
load -> checks -> features -> train -> survival -> economics -> explain -> robustness -> econometrics -> evaluate -> export.

    python -m src.pipeline            # full run (3 CV repeats, CatBoost blend, ablation)
    python -m src.pipeline --fast     # 1 repeat, no ablation (smoke test)
"""
from __future__ import annotations

import argparse
import logging
import time

from . import build_features, econometrics, economics, evaluate, explain, export_web, robustness, survival, train


def main(fast: bool = False) -> None:
    t0 = time.time()
    log = logging.getLogger("pipeline")
    steps = [
        ("features (load + leakage checks + features)", lambda: build_features.main()),
        ("train", lambda: train.main(fast=fast, use_cb=True, ablation=not fast)),
        ("survival", survival.main),
        ("economics", economics.main),
        ("explain", explain.main),
        ("robustness (bootstrap, tail, bundle, quiz paradox)", robustness.main),
        ("econometrics (logit, LR, VIF, log-rank, Cox, DeLong, Hosmer-Lemeshow)", econometrics.main),
        ("evaluate (PR-AUC, log loss, Brier, thresholds, train/val gap, learning curve, calibration)", evaluate.main),
        ("export", export_web.main),
    ]
    for name, fn in steps:
        t = time.time()
        fn()
        log.info("step %-45s done in %5.1fs", name, time.time() - t)
    log.info("pipeline finished in %.0fs", time.time() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args().fast)
