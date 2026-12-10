import { Card, Kpi, PageHeader, fmt } from "@/components/ui";
import { SurvivalExplorer } from "@/components/charts";
import { retention } from "@/lib/data";

export default function RetentionPage() {
  const o = retention.overall;
  return (
    <>
      <PageHeader eyebrow="Part B · lifetime" title="How retention falls from one paid period to the next">
        Discrete-time Kaplan–Meier on the renewals table. Completed renewals are survived transitions; the 30-day label closes
        each training student&apos;s story. The renewals table alone never shows churn, because every story is cut at expires_at.
      </PageHeader>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Kpi label="r1: period 1 → 2" value={fmt.pct(o.r1, 1)} tone="accent" />
        <Kpi label="r2: period 2 → 3" value={fmt.pct(o.r2, 1)} />
        <Kpi label="Tail retention (period ≥ 3)" value={fmt.pct(o.tail_r, 1)} />
        <Kpi label="Expected paid periods" value={o.expected_periods.toFixed(2)} sub="1 + r1 + r1·r2 + …" />
      </div>

      <Card title="Share of students still paying after t periods (95% Greenwood band)" className="mt-4">
        <SurvivalExplorer overall={o} km={retention.km_table} segments={retention.segments} />
      </Card>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card title="Period table">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted">
              <tr><th className="py-2">period</th><th>at risk</th><th>churned</th><th>retention</th><th>survival</th></tr>
            </thead>
            <tbody>
              {retention.km_table.map((r) => (
                <tr key={r.period} className="border-t border-line tabular-nums">
                  <td className="py-1.5">{r.period}</td><td>{r.at_risk}</td><td>{r.churned}</td>
                  <td>{fmt.pct(r.retention, 1)}</td><td>{fmt.pct(r.survival, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
        <Card title="How we handled cut-off stories">
          <ul className="list-disc space-y-2 pl-5 text-sm">
            <li>
              <b>Train only.</b> Every training story is closed by its label, so it is fully observed. Test students are censored
              exactly at their final transition, where almost all churn happens. Adding them would inflate r1 to{" "}
              {fmt.pct(retention.biased_comparison.r1, 1)} (informative censoring).
            </li>
            <li>
              <b>Any return vs same-subscription.</b> The label counts a new subscription to any room. Same-subscription
              renewal at transition 1 is at least {fmt.pct(retention.history[0].same_sub_lower_bound, 1)}; any return is{" "}
              {fmt.pct(retention.history[0].any_return, 1)}. Both pay the platform, so economics uses any return.
            </li>
            <li>
              <b>Tail.</b> Periods with fewer than 40 students at risk use the pooled retention of periods ≥ 3. Segment hazards are
              shrunk toward the overall curve (30 pseudo-students).
            </li>
            <li>
              <b>Units.</b> One period equals one plan period (1, 3 or 6 months), so prices are per period too.
            </li>
          </ul>
        </Card>
      </div>
    </>
  );
}
