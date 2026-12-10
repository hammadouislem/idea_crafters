"use client";

import { useState } from "react";

type Cell = { ad_cost: number; commission: number; ltv_multiple: number; payback_ratio: number; viable: boolean; pass_ltv: boolean; pass_payback: boolean };

const LABELS: Record<string, string> = {
  overall: "Median student (3,500 DZD, overall retention)",
  overall_stress20: "Median student, ad students retain 20% less",
  "1m": "1-month plans",
  "3m": "3-month plans",
  "6m": "6-month plans",
};

function color(c: Cell): string {
  if (c.viable) return "var(--good)";
  if (c.pass_ltv || c.pass_payback) return "var(--warn)";
  return "var(--bad)";
}

export default function Heatmap({ grids }: { grids: Record<string, Cell[]> }) {
  const keys = Object.keys(grids);
  const [k, setK] = useState(keys[0]);
  const g = grids[k];
  const ads = [...new Set(g.map((c) => c.ad_cost))].sort((a, b) => a - b);
  const coms = [...new Set(g.map((c) => c.commission))].sort((a, b) => b - a);
  const at = (a: number, c: number) => g.find((x) => x.ad_cost === a && x.commission === c)!;
  return (
    <div>
      <div className="mb-4 flex flex-wrap gap-2">
        {keys.map((x) => (
          <button
            key={x}
            onClick={() => setK(x)}
            className={`rounded-full border px-3 py-1 text-xs ${k === x ? "border-accent bg-accent/10 text-accent" : "border-line text-muted hover:text-ink"}`}
          >
            {LABELS[x] ?? x}
          </button>
        ))}
      </div>
      <div className="overflow-x-auto">
        <table className="border-separate border-spacing-0.5 text-[10px]">
          <thead>
            <tr>
              <th className="pr-2 text-right font-normal text-muted">commission ↓ / ad cost →</th>
              {ads.map((a) => (
                <th key={a} className="w-12 font-normal text-muted">{(a / 1000).toFixed(2)}k</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {coms.map((c) => (
              <tr key={c}>
                <td className="pr-2 text-right text-muted">{Math.round(c * 100)}%</td>
                {ads.map((a) => {
                  const cell = at(a, c);
                  return (
                    <td
                      key={a}
                      title={`ad ${a} DZD, commission ${Math.round(c * 100)}%: lifetime ${cell.ltv_multiple.toFixed(2)}×, payback ${(cell.payback_ratio * 100).toFixed(0)}%`}
                      className="h-7 w-12 rounded text-center font-medium text-white tabular-nums"
                      style={{ background: color(cell), opacity: 0.35 + 0.65 * Math.min(cell.ltv_multiple / 4, 1) }}
                    >
                      {cell.ltv_multiple.toFixed(1)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="mt-3 flex flex-wrap gap-4 text-xs text-muted">
        <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-good" />viable (both rules)</span>
        <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-warn" />passes one rule</span>
        <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm bg-bad" />fails both</span>
        <span>cell value = lifetime platform share ÷ ad cost</span>
      </div>
    </div>
  );
}
