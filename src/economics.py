"""Part B unit economics of paid ads + Explore marketplace.

Per marketplace student, with price P per period and retention r_1, r_2, ...:
    E[periods]          = 1 + r1 + r1*r2 + ...                      (from survival.py)
    c'                  = commission - CARD_FEE * online_share     (platform net take rate)
    platform lifetime   = c' * P * E
    teacher lifetime    = (1 - commission) * P * E
Viable for the platform  <=>  c'*P*E >= 3*A   AND   c'*P*(1 + r1) >= A   (A = ad cost)
Break-even constant retention for the 3x rule:   r* = 1 - c'*P / (3*A)
Minimum price per period for payback:            P_min = A / (c' * (1 + r1))
Minimum price per period for the 3x rule:        P_min3 = 3*A / (c' * E)
Teacher: a marketplace student is worth (1-c)*P*E vs 0.9*P*E for an own student;
it leaves the teacher better off only if the student is incremental.

The same formulas are mirrored in web/lib/economics.ts (tested against
outputs/economics_base_case.json).
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config
from .load import load_split

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- core formulas
def expected_periods(r: list[float], tail_r: float, horizon: int = config.MAX_PERIODS,
                     discount: float = 0.0) -> float:
    """E[periods] with retention r (r[0] = r1) then constant tail; ``discount`` scales every r."""
    rr = (list(r) + [tail_r] * horizon)[:horizon]
    rr = np.clip(np.array(rr) * (1 - discount), 0, 0.9999)
    return float(1 + np.cumprod(rr).sum())


def net_take(commission: float, online_share: float) -> float:
    return commission - config.CARD_FEE * online_share


@dataclass
class Verdict:
    price: float
    ad_cost: float
    commission: float
    online_share: float
    r1: float
    expected_periods: float
    net_take: float
    platform_ltv: float
    teacher_ltv: float
    ltv_multiple: float
    payback_2p: float
    pass_ltv: bool
    pass_payback: bool
    viable: bool
    r_star_const: float
    r1_needed_payback: float
    p_min_payback: float
    p_min_ltv: float


def evaluate(price: float, ad_cost: float, commission: float, online_share: float,
             r1: float, exp_periods: float) -> Verdict:
    c = net_take(commission, online_share)
    plat = c * price * exp_periods
    payback = c * price * (1 + r1)
    return Verdict(
        price=price, ad_cost=ad_cost, commission=commission, online_share=online_share, r1=r1,
        expected_periods=exp_periods, net_take=c, platform_ltv=plat,
        teacher_ltv=(1 - commission) * price * exp_periods, ltv_multiple=plat / ad_cost,
        payback_2p=payback, pass_ltv=plat >= config.LTV_MULTIPLE * ad_cost,
        pass_payback=payback >= ad_cost,
        viable=bool(plat >= config.LTV_MULTIPLE * ad_cost and payback >= ad_cost),
        r_star_const=1 - c * price / (config.LTV_MULTIPLE * ad_cost),
        r1_needed_payback=ad_cost / (c * price) - 1,
        p_min_payback=ad_cost / (c * (1 + r1)),
        p_min_ltv=config.LTV_MULTIPLE * ad_cost / (c * exp_periods),
    )


# --------------------------------------------------------------------------- data inputs
def measured_online_share() -> float:
    """Share of completed payment VALUE paid online (card fee base), train+test."""
    tot, onl = 0.0, 0.0
    for name in ("train", "test"):
        p = pd.read_csv((config.TRAIN_DIR if name == "train" else config.TEST_DIR) / "payments.csv")
        p = p[p["status"] == "completed"]
        tot += p["amount_dzd"].sum()
        onl += p.loc[p["channel"] == "online", "amount_dzd"].sum()
    return float(onl / tot)


def price_distribution() -> pd.DataFrame:
    tr = load_split("train")
    s = tr["subscriptions"].merge(tr["plans"][["plan_id", "price_dzd", "duration_months"]], on="plan_id")
    return s[["subscription_id", "price_dzd", "duration_months"]]


def grid(price: float, online: float, r1: float, r: list[float], tail: float,
         discount: float = 0.0) -> list[dict]:
    E = expected_periods(r, tail, discount=discount)
    r1d = r1 * (1 - discount)
    out = []
    for a in np.arange(config.AD_COST_RANGE[0], config.AD_COST_RANGE[1] + 1, 250):
        for c in np.round(np.arange(config.COMMISSION_RANGE[0], config.COMMISSION_RANGE[1] + 1e-9, 0.01), 2):
            v = evaluate(price, float(a), float(c), online, r1d, E)
            out.append(dict(ad_cost=float(a), commission=float(c), ltv_multiple=round(v.ltv_multiple, 3),
                            payback_ratio=round(v.payback_2p / a, 3), viable=v.viable,
                            pass_ltv=v.pass_ltv, pass_payback=v.pass_payback))
    return out


def main() -> dict:
    surv = json.loads((config.OUT_DIR / "survival.json").read_text())
    ov = surv["overall"]
    r, tail, r1 = ov["r"], ov["tail_r"], ov["r1"]
    online = measured_online_share()
    prices = price_distribution()
    E0 = expected_periods(r, tail)

    base = {}
    for plan, g in prices.groupby("duration_months"):
        seg = next((x for x in surv["segments"]["plan"] if x["value"] == f"{plan}m"), None)
        P = float(g["price_dzd"].median())
        v = evaluate(P, config.AD_COST_BASE, config.COMMISSION_BASE, online, seg["r1"], seg["expected_periods"])
        base[f"{plan}m"] = asdict(v) | {"n": int(len(g))}
    overall_P = float(prices["price_dzd"].median())
    base_overall = asdict(evaluate(overall_P, config.AD_COST_BASE, config.COMMISSION_BASE, online, r1, E0))

    # share of students whose own price passes, base case, overall retention
    per_student = [evaluate(float(p), config.AD_COST_BASE, config.COMMISSION_BASE, online, r1, E0)
                   for p in prices["price_dzd"]]
    share_viable = float(np.mean([v.viable for v in per_student]))
    share_payback = float(np.mean([v.pass_payback for v in per_student]))
    share_ltv = float(np.mean([v.pass_ltv for v in per_student]))

    # best case corner of the range (A=1500, c=30%)
    best = asdict(evaluate(overall_P, config.AD_COST_RANGE[0], config.COMMISSION_RANGE[1], online, r1, E0))
    share_viable_best = float(np.mean([evaluate(float(p), config.AD_COST_RANGE[0], config.COMMISSION_RANGE[1],
                                                online, r1, E0).viable for p in prices["price_dzd"]]))

    # stress test: ad-acquired students retain less
    stress = []
    for disc in config.AD_RETENTION_DISCOUNTS:
        Ed = expected_periods(r, tail, discount=disc)
        v = evaluate(overall_P, config.AD_COST_BASE, config.COMMISSION_BASE, online, r1 * (1 - disc), Ed)
        vb = evaluate(overall_P, config.AD_COST_RANGE[0], config.COMMISSION_RANGE[1], online, r1 * (1 - disc), Ed)
        stress.append(dict(discount=disc, r1=round(r1 * (1 - disc), 4), expected_periods=round(Ed, 3),
                           ltv_multiple_base=round(v.ltv_multiple, 3), viable_base=v.viable,
                           ltv_multiple_best=round(vb.ltv_multiple, 3), viable_best=vb.viable,
                           p_min_base=round(max(v.p_min_payback, v.p_min_ltv), 0)))

    # teacher side: marketplace (75%) vs own (90%) per student
    teacher = dict(
        own_student_share=1 - config.COMMISSION_TEACHER_BROUGHT, marketplace_share=1 - config.COMMISSION_BASE,
        own_student_ltv=round((1 - config.COMMISSION_TEACHER_BROUGHT) * overall_P * E0, 0),
        marketplace_student_ltv=round((1 - config.COMMISSION_BASE) * overall_P * E0, 0),
        max_cannibalised_share=round((1 - config.COMMISSION_BASE) / (1 - config.COMMISSION_TEACHER_BROUGHT), 4),
        note=("An incremental marketplace student adds 75% x P x E to the teacher. A student the teacher "
              "would have brought anyway but who enters via Explore costs the teacher 15% x P x E. "
              "Net gain per Explore student >= 0 iff cannibalised share <= 0.75/0.90 = 83%. "
              "Attribution rule: a student who follows the teacher's referral link, or who already "
              "interacted with the teacher's room before the ad click, stays at 10%."),
    )

    grids = {
        "overall": grid(overall_P, online, r1, r, tail),
        "overall_stress20": grid(overall_P, online, r1, r, tail, discount=0.2),
    }
    for plan, g in prices.groupby("duration_months"):
        seg = next(x for x in surv["segments"]["plan"] if x["value"] == f"{plan}m")
        grids[f"{plan}m"] = grid(float(g["price_dzd"].median()), online, seg["r1"], seg["r"], seg["tail_r"])

    # segment table: viability at base case with each segment's median price and retention
    seg_rows = []
    for segname, rows in surv["segments"].items():
        for x in rows:
            v = evaluate(x["median_price"], config.AD_COST_BASE, config.COMMISSION_BASE, online,
                         x["r1"], x["expected_periods"])
            seg_rows.append(dict(segment=segname, value=x["value"], n=x["n"], label_rate=x["label_rate"],
                                 r1=x["r1"], expected_periods=x["expected_periods"], median_price=x["median_price"],
                                 platform_ltv=round(v.platform_ltv, 0), teacher_ltv=round(v.teacher_ltv, 0),
                                 ltv_multiple=round(v.ltv_multiple, 2),
                                 payback_ratio=round(v.payback_2p / v.ad_cost, 2), viable=v.viable,
                                 r_star=round(v.r_star_const, 3)))

    price_hist = prices.groupby(["duration_months", "price_dzd"]).size().rename("n").reset_index()
    res = dict(
        assumptions=dict(ad_cost=config.AD_COST_BASE, ad_cost_range=config.AD_COST_RANGE,
                         commission=config.COMMISSION_BASE, commission_range=config.COMMISSION_RANGE,
                         commission_teacher=config.COMMISSION_TEACHER_BROUGHT, card_fee=config.CARD_FEE,
                         ltv_multiple=config.LTV_MULTIPLE, payback_periods=config.PAYBACK_PERIODS),
        online_share=round(online, 4), retention=dict(r=r, r1=r1, tail_r=tail, expected_periods=round(E0, 3)),
        base_overall=base_overall, base_by_plan=base,
        share_students_viable_base=round(share_viable, 4), share_students_payback_base=round(share_payback, 4),
        share_students_ltv_base=round(share_ltv, 4),
        best_corner=best, share_students_viable_best_corner=round(share_viable_best, 4),
        stress=stress, teacher=teacher, grids=grids, segments=seg_rows,
        price_hist=price_hist.to_dict(orient="records"),
    )
    (config.OUT_DIR / "economics.json").write_text(json.dumps(res, indent=2, default=float))
    (config.OUT_DIR / "economics_base_case.json").write_text(json.dumps(base_overall, indent=2, default=float))
    log.info("online share %.3f | base overall: P=%.0f LTVx=%.2f payback=%.0f viable=%s r*=%.3f Pmin=%.0f",
             online, overall_P, base_overall["ltv_multiple"], base_overall["payback_2p"], base_overall["viable"],
             base_overall["r_star_const"], max(base_overall["p_min_payback"], base_overall["p_min_ltv"]))
    log.info("share of students viable: base %.1f%% | best corner %.1f%%", 100 * share_viable, 100 * share_viable_best)
    return res


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    res = main()
    for k, v in res["base_by_plan"].items():
        print(k, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()})
    print(pd.DataFrame(res["stress"]).to_string())
    print(res["teacher"])
    print(pd.DataFrame(res["segments"]).query("viable").to_string())
