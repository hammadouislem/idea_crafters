"use client";

import { useMemo, useState } from "react";
import {
  Area, Bar, BarChart, CartesianGrid, Cell, ComposedChart, Line, LineChart, ReferenceLine,
  ResponsiveContainer, Tooltip, XAxis, YAxis, Legend,
} from "recharts";

const axis = { stroke: "var(--muted)", fontSize: 11, tickLine: false };
const tip = {
  contentStyle: { background: "var(--panel)", border: "1px solid var(--line)", borderRadius: 8, fontSize: 12 },
  labelStyle: { color: "var(--muted)" },
};

export function RocChart({ roc, auc }: { roc: { fpr: number; tpr: number }[]; auc: number }) {
  const data = roc.map((p) => ({ ...p, diag: p.fpr }));
  return (
    <ResponsiveContainer width="100%" height={260}>
      <LineChart data={data} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
        <CartesianGrid stroke="var(--line)" vertical={false} />
        <XAxis dataKey="fpr" type="number" domain={[0, 1]} {...axis} tickFormatter={(v) => v.toFixed(1)} />
        <YAxis domain={[0, 1]} {...axis} tickFormatter={(v) => v.toFixed(1)} width={32} />
        <Tooltip {...tip} formatter={(v: number) => v.toFixed(3)} />
        <Line dataKey="diag" stroke="var(--line)" dot={false} strokeDasharray="4 4" isAnimationActive={false} name="random" />
        <Line dataKey="tpr" stroke="var(--accent)" strokeWidth={2.5} dot={false} name={`OOF AUC ${auc.toFixed(3)}`} />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function FoldBars({ folds, mean }: { folds: number[]; mean: number }) {
  const data = folds.map((auc, i) => ({ fold: `R${Math.floor(i / 5) + 1}F${(i % 5) + 1}`, auc }));
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
        <CartesianGrid stroke="var(--line)" vertical={false} />
        <XAxis dataKey="fold" {...axis} interval={0} angle={-45} textAnchor="end" height={45} />
        <YAxis domain={[0.75, 0.9]} {...axis} width={40} />
        <Tooltip {...tip} formatter={(v: number) => v.toFixed(4)} />
        <ReferenceLine y={mean} stroke="var(--accent)" strokeDasharray="4 4" />
        <Bar dataKey="auc" fill="var(--accent-2)" radius={[3, 3, 0, 0]} />
      </BarChart>
    </ResponsiveContainer>
  );
}

const GROUP_COLOR: Record<string, string> = {
  learning: "var(--accent)", engagement: "var(--accent-2)", payments: "var(--warn)",
  renewal_intent: "var(--good)", cross_room: "var(--bad)", context: "var(--muted)",
};

export function ShapBars({ rows }: { rows: { feature: string; mean_abs_shap: number; group: string; direction: number | null }[] }) {
  return (
    <ResponsiveContainer width="100%" height={Math.max(260, rows.length * 24)}>
      <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 8 }}>
        <CartesianGrid stroke="var(--line)" horizontal={false} />
        <XAxis type="number" {...axis} />
        <YAxis type="category" dataKey="feature" {...axis} width={170} />
        <Tooltip
          {...tip}
          formatter={(v: number, _n, p) => {
            const d = p.payload.direction;
            const dir = d === null ? "" : d > 0 ? " (higher → renews more)" : " (higher → renews less)";
            return [`${v.toFixed(3)}${dir}`, p.payload.group];
          }}
        />
        <Bar dataKey="mean_abs_shap" radius={[0, 3, 3, 0]}>
          {rows.map((r) => (
            <Cell key={r.feature} fill={GROUP_COLOR[r.group] ?? "var(--muted)"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function GroupLegend() {
  return (
    <div className="mt-3 flex flex-wrap gap-3 text-xs text-muted">
      {Object.entries(GROUP_COLOR).map(([g, c]) => (
        <span key={g} className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-sm" style={{ background: c }} />
          {g.replace("_", " ")}
        </span>
      ))}
    </div>
  );
}

type Curve = { segment: string; value: string; n: number; survival: number[]; r1: number; expected_periods: number };
const PALETTE = ["var(--accent)", "var(--accent-2)", "var(--warn)", "var(--bad)", "var(--good)", "#a855f7", "#0ea5e9", "#f97316", "#84cc16", "#ec4899"];

export function SurvivalExplorer({
  overall, km, segments,
}: {
  overall: { survival: number[] };
  km: { period: number; ci_low: number; ci_high: number; survival: number }[];
  segments: Record<string, Curve[]>;
}) {
  const keys = Object.keys(segments);
  const [seg, setSeg] = useState<string>("none");
  const data = useMemo(() => {
    const n = 9;
    return Array.from({ length: n }, (_, t) => {
      const row: Record<string, number> = { period: t, overall: overall.survival[t] };
      const k = km.find((r) => r.period === t);
      if (t === 0) row.band = 0, row.lo = 1;
      if (k) {
        row.lo = k.ci_low;
        row.band = k.ci_high - k.ci_low;
      }
      if (seg !== "none") for (const c of segments[seg]) row[c.value] = c.survival[t];
      return row;
    });
  }, [seg, overall, km, segments]);
  const curves = seg === "none" ? [] : segments[seg];
  return (
    <div>
      <div className="mb-4 flex flex-wrap gap-2">
        {["none", ...keys].map((k) => (
          <button
            key={k}
            onClick={() => setSeg(k)}
            className={`rounded-full border px-3 py-1 text-xs ${
              seg === k ? "border-accent bg-accent/10 text-accent" : "border-line text-muted hover:text-ink"
            }`}
          >
            {k === "none" ? "overall" : k.replace("_", " ")}
          </button>
        ))}
      </div>
      <ResponsiveContainer width="100%" height={340}>
        <ComposedChart data={data} margin={{ top: 8, right: 16, bottom: 16, left: 0 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis dataKey="period" {...axis} label={{ value: "paid periods completed", position: "insideBottom", offset: -8, fill: "var(--muted)", fontSize: 11 }} />
          <YAxis domain={[0, 1]} {...axis} tickFormatter={(v) => `${Math.round(v * 100)}%`} width={40} />
          <Tooltip {...tip} formatter={(v: number, n: string) => (n === "lo" || n === "band" ? [null, null] : [`${(v * 100).toFixed(1)}%`, n])} />
          <Area type="stepAfter" dataKey="lo" stackId="ci" stroke="none" fill="transparent" isAnimationActive={false} legendType="none" />
          <Area type="stepAfter" dataKey="band" stackId="ci" stroke="none" fill="var(--accent)" fillOpacity={0.12} isAnimationActive={false} legendType="none" />
          <Line dataKey="overall" type="stepAfter" stroke={seg === "none" ? "var(--accent)" : "var(--muted)"} strokeWidth={seg === "none" ? 2.5 : 1.5} strokeDasharray={seg === "none" ? undefined : "4 4"} dot={false} />
          {curves.map((c, i) => (
            <Line key={c.value} dataKey={c.value} type="stepAfter" stroke={PALETTE[i % PALETTE.length]} strokeWidth={2} dot={false} />
          ))}
          {seg !== "none" && <Legend wrapperStyle={{ fontSize: 11 }} />}
        </ComposedChart>
      </ResponsiveContainer>
      {seg !== "none" && (
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted">
              <tr><th className="py-2 pr-4">{seg}</th><th className="pr-4">students</th><th className="pr-4">r1</th><th>E[periods]</th></tr>
            </thead>
            <tbody>
              {curves.map((c) => (
                <tr key={c.value} className="border-t border-line">
                  <td className="py-1.5 pr-4">{c.value}</td>
                  <td className="pr-4 tabular-nums">{c.n}</td>
                  <td className="pr-4 tabular-nums">{(c.r1 * 100).toFixed(1)}%</td>
                  <td className="tabular-nums">{c.expected_periods.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

export function GapBars({ rows }: { rows: { driver: string; gap: number }[] }) {
  const data = [...rows].sort((a, b) => b.gap - a.gap).map((r) => ({ ...r, pts: +(r.gap * 100).toFixed(1) }));
  return (
    <ResponsiveContainer width="100%" height={300}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 8 }}>
        <CartesianGrid stroke="var(--line)" horizontal={false} />
        <XAxis type="number" {...axis} unit=" pts" />
        <YAxis type="category" dataKey="driver" {...axis} width={170} />
        <Tooltip {...tip} formatter={(v: number) => `${v} pts`} />
        <ReferenceLine x={0} stroke="var(--muted)" />
        <Bar dataKey="pts" radius={[0, 3, 3, 0]}>
          {data.map((r) => (
            <Cell key={r.driver} fill={r.gap >= 0.1 ? "var(--accent)" : "var(--muted)"} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function LearningCurve({ points }: { points: { train_size: number; train_auc: number; val_auc: number }[] }) {
  return (
    <ResponsiveContainer width="100%" height={200}>
      <LineChart data={points} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
        <CartesianGrid stroke="var(--line)" vertical={false} />
        <XAxis dataKey="train_size" {...axis} />
        <YAxis domain={[0.78, 1]} {...axis} width={36} tickFormatter={(v) => v.toFixed(2)} />
        <Tooltip {...tip} formatter={(v: number) => v.toFixed(3)} />
        <Line dataKey="train_auc" name="train" stroke="var(--muted)" dot />
        <Line dataKey="val_auc" name="validation" stroke="var(--accent)" strokeWidth={2.5} dot />
      </LineChart>
    </ResponsiveContainer>
  );
}

export function CalibrationCurve({ curve }: { curve: { mean_predicted: number; observed: number }[] }) {
  const data = curve.map((c) => ({ ...c, diag: c.mean_predicted }));
  return (
    <ResponsiveContainer width="100%" height={200}>
      <LineChart data={data} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
        <CartesianGrid stroke="var(--line)" vertical={false} />
        <XAxis dataKey="mean_predicted" type="number" domain={[0, 1]} {...axis} tickFormatter={(v) => v.toFixed(1)} />
        <YAxis domain={[0, 1]} {...axis} width={32} tickFormatter={(v) => v.toFixed(1)} />
        <Tooltip {...tip} formatter={(v: number) => v.toFixed(3)} />
        <Line dataKey="diag" name="perfect" stroke="var(--line)" strokeDasharray="4 4" dot={false} />
        <Line dataKey="observed" name="observed" stroke="var(--accent)" strokeWidth={2.5} />
      </LineChart>
    </ResponsiveContainer>
  );
}
