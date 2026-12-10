import { Badge, Card, fmt } from "@/components/ui";
import { robustness as r } from "@/lib/data";

const LABEL: Record<string, string> = {
  overall: "Median student (3,500 DZD)",
  "1m": "1-month plans (3,500)",
  "3m": "3-month plans at today's price (3,000)",
  "6m": "6-month plans (7,000)",
  bundle_3m: "3-month bundle at 9,000 DZD",
};

const ci = (c: [number, number], f: (x: number) => string) => `${f(c[0])} – ${f(c[1])}`;

export function BootstrapCard() {
  return (
    <Card title={`How sure are we? Bootstrap, ${r.n_boot} resamples of students (90% intervals)`}>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] text-sm">
          <thead className="text-left text-xs text-muted">
            <tr><th className="py-2">case</th><th>students</th><th>r1</th><th>E[periods]</th><th>lifetime × ad cost</th><th>payback</th><th>viable in</th></tr>
          </thead>
          <tbody>
            {Object.entries(r.bootstrap).map(([k, b]) => (
              <tr key={k} className="border-t border-line tabular-nums">
                <td className="py-1.5 pr-2">{LABEL[k] ?? k}</td>
                <td>{b.n}</td>
                <td>{ci(b.r1_90ci, (x) => fmt.pct(x))}</td>
                <td>{ci(b.expected_periods_90ci, (x) => x.toFixed(1))}</td>
                <td>{ci(b.ltv_multiple_90ci, (x) => `${x.toFixed(1)}×`)}</td>
                <td>{ci(b.payback_ratio_90ci, (x) => fmt.pct(x))}</td>
                <td className={b.p_viable >= 0.9 ? "font-semibold text-good" : b.p_viable <= 0.1 ? "text-bad" : "text-warn"}>{fmt.pct(b.p_viable)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-muted">
        Each plan&apos;s curve is shrunk toward the overall curve of the same resample, so the uncertainty of the shrinkage is included.
        The 6-month plan passes the 3× rule in most resamples but misses payback.
      </p>
    </Card>
  );
}

export function TailCard() {
  return (
    <Card title="Tail sensitivity: retention after period 3">
      <table className="w-full text-sm">
        <thead className="text-left text-xs text-muted">
          <tr><th className="py-2">tail retention</th><th>E[periods]</th><th>lifetime ×</th><th>payback</th><th /></tr>
        </thead>
        <tbody>
          {r.tail.map((t) => (
            <tr key={t.tail} className="border-t border-line tabular-nums">
              <td className="py-1.5">{fmt.pct(t.tail)}</td><td>{t.expected_periods.toFixed(2)}</td>
              <td>{fmt.x(t.ltv_multiple)}</td><td>{fmt.pct(t.payback_ratio)}</td><td><Badge ok={t.viable} /></td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-3 text-xs text-muted">The base-case verdict does not depend on the tail. Payback uses only r1, which is measured on all 4,528 students.</p>
    </Card>
  );
}

export function BundleCard() {
  const b = r.bundle;
  return (
    <Card title={`3-month bundle pricing: viable from ${b.min_viable_price_rounded.toLocaleString()} DZD`}>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[520px] text-sm">
          <thead className="text-left text-xs text-muted">
            <tr><th className="py-2">price</th><th>discount vs 3 × monthly</th><th>lifetime ×</th><th>payback</th><th>can lose up to</th><th /></tr>
          </thead>
          <tbody>
            {b.grid.filter((g) => g.price >= 6500 && g.price <= 10500).map((g) => (
              <tr key={g.price} className={`border-t border-line tabular-nums ${g.price === 9000 ? "bg-accent/5" : ""}`}>
                <td className="py-1.5">{g.price.toLocaleString()}</td>
                <td>{fmt.pct(g.discount_vs_3_months)}</td>
                <td>{fmt.x(g.ltv_multiple)}</td>
                <td>{fmt.pct(g.payback_ratio)}</td>
                <td>{g.viable ? `${fmt.pct(g.max_conversion_drop)} of buyers` : "—"}</td>
                <td><Badge ok={g.viable} /></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-xs text-muted">
        &ldquo;Can lose up to&rdquo;: if the bundle converts fewer ad clicks, the ad cost per paying student rises as 1 / (1 − drop). Demand
        exists: {fmt.pct((r.plan_mix["3m"] ?? 0) + (r.plan_mix["6m"] ?? 0))} of students already choose a 3- or 6-month plan. Retention
        uses the observed 3-month curve (r1 {fmt.pct(b.r1_3m)}).
      </p>
    </Card>
  );
}

export function QuizParadox() {
  const order = ["low", "mid", "high"];
  const cell = (c: string, s: string) => r.quiz.cells.find((x) => x.completion === c && x.score === s)!;
  const bg = (v: number) => (v >= 0.7 ? "bg-good/25" : v >= 0.35 ? "bg-warn/20" : "bg-bad/20");
  return (
    <Card title="The quiz paradox, resolved: renewal rate by quiz score within completion level">
      <div className="overflow-x-auto">
        <table className="text-sm">
          <thead className="text-xs text-muted">
            <tr><th className="pr-4 text-left font-normal">completion ↓ / quiz score →</th>{order.map((s) => <th key={s} className="w-28 py-2 font-normal">{s}</th>)}</tr>
          </thead>
          <tbody>
            {[...order].reverse().map((c) => (
              <tr key={c}>
                <td className="pr-4 text-xs text-muted">{c}</td>
                {order.map((s) => {
                  const x = cell(c, s);
                  return (
                    <td key={s} className="p-0.5">
                      <div className={`rounded-md py-2 text-center tabular-nums ${bg(x.rate)}`}>
                        <div className="font-semibold">{fmt.pct(x.rate)}</div>
                        <div className="text-[10px] text-muted">n={x.n}</div>
                      </div>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 text-sm text-muted">
        High scorers who keep progressing renew 96% of the time; high scorers who stall renew 1%. Low scorers renew about 46% whatever
        their completion. &ldquo;Masters leave&rdquo; is wrong: <b>capable students who stop progressing leave</b>. That gives a targetable
        action ({fmt.pct(r.quiz.stalled_high_scorers_share_of_all, 1)} of students).
      </p>
    </Card>
  );
}
