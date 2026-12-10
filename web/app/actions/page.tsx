import { Badge, Card, PageHeader, fmt } from "@/components/ui";
import { GapBars } from "@/components/charts";
import { actions } from "@/lib/data";
import { QuizParadox } from "@/components/Robustness";

const SCEN: Record<string, string> = {
  today: "Today, 1-month plan",
  all_actions_1m: "All retention actions, 1-month plan",
  bundle_3m_no_actions: "3-month prepaid bundle",
  bundle_3m_all_actions: "3-month bundle + all actions",
};

export default function ActionsPage() {
  const s = actions.summary;
  return (
    <>
      <PageHeader eyebrow="Part B · question 2" title="Retention actions help, but longer prepaid plans are what pass payback">
        Lifts come from a model what-if. Students in the weak segment get the behaviour of a random student from the strong
        segment, the Part A model re-predicts with every other feature held fixed, and we assume the action moves 30% of them.
        This is more conservative than the raw gaps (+{(s.total_naive_lift * 100).toFixed(1)} pts naive vs +
        {(s.total_lift * 100).toFixed(1)} pts here). Even at r1 = 100%, a plan below {fmt.dzd(s.payback_floor_price)} per period
        cannot pay back 2,500 DZD in two periods.
      </PageHeader>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="Observed renewal gap by driver (strong vs weak segment)">
          <GapBars rows={actions.gaps} />
          <p className="mt-2 text-xs text-muted">
            Auto-renew, payment friction, cross-room use and room identity show almost no gap. We do not build actions on them.
          </p>
        </Card>
        <Card title="Scenarios, base case (ad cost 2,500 DZD, 25% commission)">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted">
              <tr><th className="py-2">scenario</th><th>r1</th><th>× ad cost</th><th>payback</th><th /></tr>
            </thead>
            <tbody>
              {Object.entries(s.scenarios).map(([k, v]) => (
                <tr key={k} className="border-t border-line tabular-nums">
                  <td className="py-2 pr-2">{SCEN[k] ?? k}{v.price ? ` (${v.price.toLocaleString()} DZD)` : ""}</td>
                  <td>{fmt.pct(v.r1)}</td>
                  <td className={v.ltv_multiple >= 3 ? "text-good" : "text-bad"}>{fmt.x(v.ltv_multiple)}</td>
                  <td className={v.payback_ratio >= 1 ? "text-good" : "text-bad"}>{fmt.pct(v.payback_ratio)}</td>
                  <td><Badge ok={v.viable} /></td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-xs text-muted">
            The bundle is priced at 2.6× the monthly price (≈13% discount) and uses the observed 3-month retention curve. Total lift
            from all actions: +{(s.total_lift * 100).toFixed(1)} pts on the renewal rate.
          </p>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 md:grid-cols-2 xl:grid-cols-3">
        {actions.actions.map((a) => (
          <Card key={a.id}>
            <div className="flex items-start justify-between gap-2">
              <h3 className="text-sm font-semibold">{a.title}</h3>
              <span className="shrink-0 rounded-full bg-accent/10 px-2 py-0.5 text-[10px] font-medium uppercase text-accent">{a.lever}</span>
            </div>
            <p className="mt-2 text-sm text-muted">{a.what}</p>
            <dl className="mt-4 grid grid-cols-3 gap-2 text-xs">
              <div><dt className="text-muted">driver gap</dt><dd className="text-base font-semibold tabular-nums">{(a.observed_gap * 100).toFixed(1)} pts</dd></div>
              <div><dt className="text-muted">weak segment</dt><dd className="text-base font-semibold tabular-nums">{fmt.pct(a.weak_share)}</dd></div>
              <div><dt className="text-muted">model lift</dt><dd className="text-base font-semibold tabular-nums text-accent">+{(a.lift * 100).toFixed(1)} pts</dd></div>
            </dl>
            <div className="mt-3 flex items-center justify-between border-t border-line pt-3 text-xs">
              <span className="text-muted">evidence: {a.evidence} · naive gap lift +{(a.naive_lift * 100).toFixed(1)}</span>
              <span className="tabular-nums">r1 → {fmt.pct(a.scenario_1m.r1)} vs r* {fmt.pct(a.scenario_1m.r_star)}</span>
            </div>
          </Card>
        ))}
      </div>

      <div className="mt-4"><QuizParadox /></div>

      <Card title="One honest limit" className="mt-4">
        <p className="text-sm">
          Every number here comes from students whose own teacher brought them. Ad-acquired students have no prior bond, so their
          retention is likely lower. With a 20% retention discount even the best corner of the range fails. Recommendation: run a
          capped ad pilot (e.g. 300 paying students, 3-month bundles only) and use the Part A model on their first-month behaviour
          to measure their real r1 before scaling.
        </p>
      </Card>
    </>
  );
}
