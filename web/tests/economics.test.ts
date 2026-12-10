// Run with: npm test   (node --test, native TypeScript type stripping, Node >= 22.18)
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { evaluate, expectedPeriods } from "../lib/economics.ts";

const py = JSON.parse(
  readFileSync(new URL("../public/data/economics.json", import.meta.url), "utf8"),
) as { base_overall: Record<string, number | boolean>; retention: { r: number[]; tail_r: number; expected_periods: number } };

test("TS formulas match the Python base case", () => {
  const b = py.base_overall;
  const v = evaluate(b.price as number, b.ad_cost as number, b.commission as number,
    b.online_share as number, b.r1 as number, b.expected_periods as number);
  for (const k of ["net_take", "platform_ltv", "teacher_ltv", "ltv_multiple", "payback_2p", "r_star_const",
    "p_min_payback", "p_min_ltv"] as const) {
    assert.ok(Math.abs(v[k] - (b[k] as number)) < 1e-6, `${k}: ts=${v[k]} py=${b[k]}`);
  }
  assert.equal(v.viable, b.viable);
});

test("expected periods match the Python survival curve", () => {
  const r = py.retention;
  assert.ok(Math.abs(expectedPeriods(r.r, r.tail_r) - r.expected_periods) < 1e-3);
});
