"""Export pipeline results as static JSON for the Next.js app + SVG charts for the slides."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

from . import config  # noqa: E402

log = logging.getLogger(__name__)

# palette shared with web/app/globals.css
INK, MUTED, GRID = "#0f172a", "#64748b", "#e2e8f0"
ACCENT, ACCENT2, BAD, GOOD, WARN = "#6366f1", "#14b8a6", "#ef4444", "#10b981", "#f59e0b"

LEAKAGE_DECISIONS = [
    "Every table cut strictly before the student's expires_at (asserted in checks.py; 0 violations found, any would be dropped and logged).",
    "All time features are relative to expires_at (days before expiry, last 7/14/30 days) or to starts_at (first 14 days); no absolute timestamps except expiry month/week (bac seasonality).",
    "analytics_events de-duplicated on all columns except event_id (1,122 train / 274 test rows dropped).",
    "Pending/failed renewal attempts and payments dated before expiry are kept: they exist at prediction time. All of them start 30-180 days before expiry (retries of past periods), none at expiry.",
    "room_id / teacher_id / wilaya_id target-encoded only inside each training fold (nested 5-fold OOF); CatBoost uses ordered target statistics.",
    "Explicit missing flags: own progress row (8%), last_accessed_at, avg_rating, wilaya_id, bac_stream; recurring_amount -> auto-renew flag.",
    "scope dropped: always 'full' in subscriptions (constant). No 12-month plans exist.",
    "Retention curve uses train only: test is censored exactly at its final transition (informative censoring would inflate r1 from 0.594 to 0.675).",
]


def _load(name: str) -> dict:
    return json.loads((config.OUT_DIR / name).read_text())


def _clean(o: object) -> object:
    """NaN/inf -> None and numpy scalars -> Python, recursively (strict JSON for the web app)."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _write(name: str, obj: object) -> None:
    config.WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)
    (config.WEB_DATA_DIR / name).write_text(json.dumps(_clean(obj), indent=1, allow_nan=False))


def build_payloads() -> dict[str, dict]:
    metrics, surv, econ, expl, rob = (_load("metrics.json"), _load("survival.json"),
                                      _load("economics.json"), _load("explain.json"), _load("robustness.json"))
    eco = _load("econometrics.json")
    evl = _load("evaluation.json") if (config.OUT_DIR / "evaluation.json").exists() else {}
    tun = _load("tuning_optuna.json") if (config.OUT_DIR / "tuning_optuna.json").exists() else {}
    oof = pd.read_csv(config.OUT_DIR / "oof.csv")
    fpr, tpr, _ = roc_curve(oof["y"], oof["oof_final"])
    idx = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
    base = econ["base_overall"]
    p_min = max(base["p_min_payback"], base["p_min_ltv"])

    models = metrics["models"]
    full = models["lgb_full"]
    ablation = [dict(name=k, auc=round(v["auc_mean"], 4), std=round(v["auc_std"], 4),
                     delta=round(v["auc_mean"] - full["auc_mean"], 4))
                for k, v in models.items()]

    verdict = dict(
        headline=("Not viable in the base case: at today's prices and retention the platform earns back "
                  f"{base['ltv_multiple']:.1f}x the ad cost over a student's lifetime (needs 3x) and only "
                  f"{100 * base['payback_2p'] / base['ad_cost']:.0f}% of it within two periods."),
        fix=(f"It becomes viable with 3-month prepaid bundles (from {rob['bundle']['min_viable_price_rounded']:,} DZD; "
             f"at 9,000 DZD it holds in {100 * rob['bootstrap']['bundle_3m']['p_viable']:.0f}% of bootstrap resamples) plus "
             "learning-driven retention actions."),
        kpis=dict(auc=metrics["final_oof_auc"], auc_std=round(full["auc_std"], 4), r1=econ["retention"]["r1"],
                  expected_periods=econ["retention"]["expected_periods"], r_star=round(base["r_star_const"], 3),
                  p_min=round(p_min, 0), median_price=base["price"], ltv_multiple=round(base["ltv_multiple"], 2),
                  payback_ratio=round(base["payback_2p"] / base["ad_cost"], 3),
                  share_viable=econ["share_students_viable_base"],
                  share_viable_best=econ["share_students_viable_best_corner"],
                  online_share=econ["online_share"], payback_floor_price=expl["action_summary"]["payback_floor_price"],
                  p_viable_base=rob["bootstrap"]["overall"]["p_viable"],
                  p_viable_bundle=rob["bootstrap"]["bundle_3m"]["p_viable"],
                  bundle_min_price=rob["bundle"]["min_viable_price_rounded"],
                  learning_ablation_auc=round(models["lgb_minus_learning"]["auc_mean"], 4) if "lgb_minus_learning" in models else None),
    )
    model = dict(
        cv=metrics["cv"], final_model=metrics["final_model"], final_oof_auc=metrics["final_oof_auc"],
        fold_auc=full["fold_auc"], auc_mean=full["auc_mean"], auc_std=full["auc_std"],
        roc=[dict(fpr=round(float(fpr[i]), 4), tpr=round(float(tpr[i]), 4)) for i in idx],
        shap_top=expl["shap_top"][:15], shap_groups=expl["shap_groups"], ablation=ablation,
        leakage=LEAKAGE_DECISIONS, n_train=metrics["n_train"], n_test=metrics["n_test"],
        positive_rate=metrics["positive_rate"],
    )
    retention = dict(overall=surv["overall"], km_table=surv["km_table"], history=surv["history"],
                     biased_comparison=surv["overall_train_plus_censored_test_BIASED"],
                     segments=surv["segments"], notes=surv["notes"])
    economics = {k: econ[k] for k in ("assumptions", "online_share", "retention", "base_overall", "base_by_plan",
                                      "stress", "teacher", "grids", "price_hist", "best_corner",
                                      "share_students_viable_base", "share_students_viable_best_corner")}
    segments = dict(rows=econ["segments"])
    actions = dict(actions=expl["actions"], summary=expl["action_summary"], gaps=expl["segment_gaps"])
    robustness = dict(bootstrap=rob["bootstrap"], tail=rob["tail_sensitivity"], bundle=rob["bundle"],
                      plan_mix=rob["plan_mix"], quiz=rob["quiz_paradox"], n_boot=rob["n_boot"], adoption=rob["adoption"])
    return dict(verdict=verdict, model=model, retention=retention, economics=economics,
                segments=segments, actions=actions, robustness=robustness, econometrics=eco,
                evaluation=dict(evaluation=evl, tuning=tun))


# --------------------------------------------------------------------------- slide charts
def _style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.yaxis.label.set_color(MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig: plt.Figure, name: str) -> None:
    for d in (config.SLIDE_ASSETS, config.FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.svg", bbox_inches="tight", transparent=True)
        fig.savefig(d / f"{name}.png", bbox_inches="tight", dpi=200, transparent=True)
    plt.close(fig)


def make_figures(p: dict[str, dict]) -> list[str]:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    names = []
    # 1. retention curve
    km = pd.DataFrame(p["retention"]["km_table"])
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.r_[0, km["period"]]
    ax.fill_between(x, np.r_[1, km["ci_low"]], np.r_[1, km["ci_high"]], color=ACCENT, alpha=0.15, step="post")
    ax.step(x, np.r_[1, km["survival"]], where="post", color=ACCENT, lw=2.5)
    for t, sv in zip(km["period"][:5], km["survival"][:5]):
        ax.annotate(f"{sv:.0%}", (t, sv), textcoords="offset points", xytext=(6, 6), color=INK, fontsize=10)
    ax.set_xlabel("paid periods completed")
    ax.set_ylabel("share of students still paying")
    ax.set_ylim(0, 1.02)
    _style(ax)
    _save(fig, "retention_curve")
    names.append("retention_curve")

    # 2. SHAP groups + top features
    top = pd.DataFrame(p["model"]["shap_top"]).head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = [ACCENT if g == "learning" else ACCENT2 if g == "engagement" else MUTED for g in top["group"]]
    ax.barh(top["feature"], top["mean_abs_shap"], color=colors)
    ax.set_xlabel("mean |SHAP|")
    _style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    _save(fig, "shap_top10")
    names.append("shap_top10")

    # 3. viability heatmap (overall, base retention)
    g = pd.DataFrame(p["economics"]["grids"]["overall"])
    piv = g.pivot(index="commission", columns="ad_cost", values="ltv_multiple").sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    im = ax.imshow(piv.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("v", [BAD, "#fde68a", GOOD]),
                   vmin=0.5, vmax=4.5, aspect="auto")
    ax.set_xticks(range(len(piv.columns)), [f"{int(c):,}" for c in piv.columns], rotation=45)
    ax.set_yticks(range(len(piv.index)), [f"{c:.0%}" for c in piv.index])
    viab = g.pivot(index="commission", columns="ad_cost", values="viable").sort_index(ascending=False)
    for i in range(viab.shape[0]):
        for j in range(viab.shape[1]):
            if viab.values[i, j]:
                ax.text(j, i, "✓", ha="center", va="center", color=INK, fontsize=9)
    ax.set_xlabel("ad cost per paying student (DZD)")
    ax.set_ylabel("commission")
    fig.colorbar(im, ax=ax, label="lifetime platform share / ad cost")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTED)
    _save(fig, "viability_heatmap")
    names.append("viability_heatmap")

    # 4. scenarios bar (LTV multiple and payback)
    sc = p["actions"]["summary"]["scenarios"]
    labels = {"today": "Today\n1-month", "all_actions_1m": "+ actions\n1-month",
              "bundle_3m_no_actions": "3-month\nbundle", "bundle_3m_all_actions": "bundle\n+ actions"}
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = np.arange(len(labels))
    ltv = [sc[k]["ltv_multiple"] for k in labels]
    pb = [sc[k]["payback_ratio"] for k in labels]
    ax.bar(xs - 0.2, ltv, 0.4, color=ACCENT, label="lifetime share / ad cost (need 3x)")
    ax.bar(xs + 0.2, pb, 0.4, color=ACCENT2, label="2-period payback / ad cost (need 1x)")
    ax.axhline(3, color=ACCENT, ls="--", lw=1)
    ax.axhline(1, color=ACCENT2, ls="--", lw=1)
    ax.set_xticks(xs, list(labels.values()))
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    _style(ax)
    _save(fig, "scenarios")
    names.append("scenarios")

    # 5. segment gaps
    gp = pd.DataFrame(p["actions"]["gaps"]).sort_values("gap")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(gp["driver"], gp["gap"] * 100, color=[ACCENT if v >= 0.1 else MUTED for v in gp["gap"]])
    ax.set_xlabel("renewal-rate gap, strong vs weak segment (points)")
    _style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    _save(fig, "driver_gaps")
    names.append("driver_gaps")

    # 6. price distribution vs payback floor
    ph = pd.DataFrame(p["economics"]["price_hist"])
    tot = ph.groupby("price_dzd")["n"].sum()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    floor = p["verdict"]["kpis"]["p_min"]
    ax.bar(tot.index, tot.values, width=400, color=[GOOD if x >= floor else MUTED for x in tot.index])
    ax.axvline(floor, color=BAD, ls="--", lw=1.5)
    ax.text(floor + 150, tot.max() * 0.9, f"min viable price\n{floor:,.0f} DZD", color=BAD, fontsize=10)
    ax.set_xlabel("price per paid period (DZD)")
    ax.set_ylabel("students")
    _style(ax)
    _save(fig, "price_vs_floor")
    names.append("price_vs_floor")

    # 7. ablation: AUC without each feature family
    ab = pd.DataFrame(p["model"]["ablation"])
    ab = ab[ab["name"].str.startswith("lgb_minus") | ab["name"].isin(["lgb_full", "lgb_compact_top15"])].copy()
    ab["label"] = (ab["name"].str.replace("lgb_minus_", "without ").str.replace("lgb_compact_top15", "compact: top 15 features")
                   .str.replace("lgb_full", "final: top 80 features").str.replace("_", " "))
    ab = ab.sort_values("auc")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.barh(ab["label"], ab["auc"], color=[BAD if a < 0.8 else ACCENT if n in ("lgb_full", "lgb_compact_top15") else MUTED
                                           for a, n in zip(ab["auc"], ab["name"])])
    for yv, a in enumerate(ab["auc"]):
        ax.text(a + 0.004, yv, f"{a:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(0.5, 0.9)
    ax.set_xlabel("CV ROC AUC")
    _style(ax)
    ax.grid(axis="x", color=GRID)
    ax.grid(axis="y", visible=False)
    _save(fig, "ablation")
    names.append("ablation")

    # 8. quiz paradox: renewal by quiz score within completion tiers
    qc = pd.DataFrame(p["robustness"]["quiz"]["cells"])
    order = ["low", "mid", "high"]
    piv = qc.pivot(index="completion", columns="score", values="rate").loc[order[::-1], order]
    nn = qc.pivot(index="completion", columns="score", values="n").loc[order[::-1], order]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.imshow(piv.values, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("q", [BAD, "#fde68a", GOOD]),
              vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{piv.values[i, j]:.0%}\nn={nn.values[i, j]}", ha="center", va="center", fontsize=11, color=INK)
    ax.set_xticks(range(3), [f"{o} score" for o in order])
    ax.set_yticks(range(3), [f"{o} completion" for o in order[::-1]])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
    _save(fig, "quiz_paradox")
    names.append("quiz_paradox")
    return names


def main() -> None:
    p = build_payloads()
    for k, v in p.items():
        _write(f"{k}.json", v)
    names = make_figures(p)
    # sanity: OOF AUC recomputed from oof.csv equals the reported one
    oof = pd.read_csv(config.OUT_DIR / "oof.csv")
    assert abs(roc_auc_score(oof["y"], oof["oof_final"]) - p["model"]["final_oof_auc"]) < 1e-3
    log.info("wrote %d JSON files to %s and figures %s", len(p), config.WEB_DATA_DIR, names)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
