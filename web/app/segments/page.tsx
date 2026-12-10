import { Badge, Card, PageHeader, fmt } from "@/components/ui";
import { segments } from "@/lib/data";

export default function SegmentsPage() {
  const groups = [...new Set(segments.rows.map((r) => r.segment))];
  return (
    <>
      <PageHeader eyebrow="Part B · segments" title="No segment is viable at its own median price in the base case">
        Each row uses the segment&apos;s own retention curve (Kaplan–Meier, shrunk toward the overall curve) and its median price.
        Scope is not a segment: every first subscription is &lsquo;full&rsquo;. There are no 12-month plans in the data.
      </PageHeader>
      <div className="space-y-4">
        {groups.map((g) => (
          <Card key={g} title={g.replace("_", " ")}>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[640px] text-sm">
                <thead className="text-left text-xs text-muted">
                  <tr>
                    <th className="py-2">value</th><th>students</th><th>30-day rate</th><th>r1</th><th>E[periods]</th>
                    <th>median price</th><th>platform LTV</th><th>teacher LTV</th><th>× ad cost</th><th>payback</th><th>r*</th><th />
                  </tr>
                </thead>
                <tbody>
                  {segments.rows.filter((r) => r.segment === g).map((r) => (
                    <tr key={r.value} className="border-t border-line tabular-nums">
                      <td className="py-1.5 pr-2">{r.value}</td>
                      <td>{r.n}</td>
                      <td>{fmt.pct(r.label_rate, 1)}</td>
                      <td>{fmt.pct(r.r1, 1)}</td>
                      <td>{r.expected_periods.toFixed(2)}</td>
                      <td>{r.median_price.toLocaleString()}</td>
                      <td>{r.platform_ltv.toLocaleString()}</td>
                      <td>{r.teacher_ltv.toLocaleString()}</td>
                      <td className={r.ltv_multiple >= 3 ? "text-good" : "text-bad"}>{fmt.x(r.ltv_multiple)}</td>
                      <td className={r.payback_ratio >= 1 ? "text-good" : "text-bad"}>{fmt.pct(r.payback_ratio)}</td>
                      <td>{fmt.pct(r.r_star)}</td>
                      <td><Badge ok={r.viable} /></td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        ))}
      </div>
    </>
  );
}
