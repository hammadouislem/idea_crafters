// Mirror of src/economics.py — keep the formulas identical.
// Tested against outputs/economics_base_case.json in tests/economics.test.ts.

export const CARD_FEE = 0.02;
export const LTV_MULTIPLE = 3;

export interface Verdict {
  price: number;
  ad_cost: number;
  commission: number;
  online_share: number;
  r1: number;
  expected_periods: number;
  net_take: number;
  platform_ltv: number;
  teacher_ltv: number;
  ltv_multiple: number;
  payback_2p: number;
  pass_ltv: boolean;
  pass_payback: boolean;
  viable: boolean;
  r_star_const: number;
  r1_needed_payback: number;
  p_min_payback: number;
  p_min_ltv: number;
}

/** E[periods] = 1 + r1 + r1 r2 + ... with a constant tail; `discount` scales every r. */
export function expectedPeriods(r: number[], tail: number, horizon = 60, discount = 0): number {
  const rr = [...r, ...Array(horizon).fill(tail)].slice(0, horizon);
  let s = 1;
  let prod = 1;
  for (const x of rr) {
    prod *= Math.min(Math.max(x * (1 - discount), 0), 0.9999);
    s += prod;
  }
  return s;
}

export function netTake(commission: number, onlineShare: number): number {
  return commission - CARD_FEE * onlineShare;
}

export function evaluate(
  price: number,
  adCost: number,
  commission: number,
  onlineShare: number,
  r1: number,
  expPeriods: number,
): Verdict {
  const c = netTake(commission, onlineShare);
  const plat = c * price * expPeriods;
  const payback = c * price * (1 + r1);
  const passLtv = plat >= LTV_MULTIPLE * adCost;
  const passPayback = payback >= adCost;
  return {
    price,
    ad_cost: adCost,
    commission,
    online_share: onlineShare,
    r1,
    expected_periods: expPeriods,
    net_take: c,
    platform_ltv: plat,
    teacher_ltv: (1 - commission) * price * expPeriods,
    ltv_multiple: plat / adCost,
    payback_2p: payback,
    pass_ltv: passLtv,
    pass_payback: passPayback,
    viable: passLtv && passPayback,
    r_star_const: 1 - (c * price) / (LTV_MULTIPLE * adCost),
    r1_needed_payback: adCost / (c * price) - 1,
    p_min_payback: adCost / (c * (1 + r1)),
    p_min_ltv: (LTV_MULTIPLE * adCost) / (c * expPeriods),
  };
}

/** Retention scenario: proportional churn reduction k applied to every period (as in explain.py). */
export function scaleRetention(r: number[], tail: number, r1Target: number): { r: number[]; tail: number } {
  const k = 1 - (1 - r1Target) / (1 - r[0]);
  const f = (x: number) => 1 - (1 - x) * (1 - k);
  return { r: r.map(f), tail: f(tail) };
}
