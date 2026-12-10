import { Badge, Card, PageHeader, fmt } from "@/components/ui";
import Simulator from "@/components/Simulator";
import Heatmap from "@/components/Heatmap";
import { economics as e } from "@/lib/data";
import { BootstrapCard, BundleCard, TailCard } from "@/components/Robustness";

export default function EconomicsPage() {
  const b = e.base_overall;
  return (
    <>
      <PageHeader eyebrow="Part B · unit economics" title="Each marketplace student, from ad click to churn">
        Platform lifetime = c′·P·E[periods] with c′ = commission − 2% × online share. Teacher lifetime = (1 − commission)·P·E.
        Viable for the platform when lifetime ≥ 3 × ad cost <b>and</b> c′·P·(1 + r1) ≥ ad cost.
      </PageHeader>

      <Card title="Simulator (same formulas as src/economics.py)">
        <Simulator r={e.retention.r} tail={e.retention.tail_r} onlineShare={e.online_share} price={b.price as number} />
      </Card>

      <Card title="Verdict over the assumption range" className="mt-4">
        <Heatmap grids={e.grids} />
      </Card>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card title="Base case by plan length (median price of that plan)">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted">
              <tr><th className="py-2">plan</th><th>students</th><th>price</th><th>r1</th><th>lifetime ×</th><th>payback</th><th /></tr>
            </thead>
            <tbody>
              {Object.entries(e.base_by_plan).map(([k, v]) => (
                <tr key={k} className="border-t border-line tabular-nums">
                  <td className="py-1.5">{k}</td>
                  <td>{v.n as number}</td>
                  <td>{fmt.dzd(v.price as number)}</td>
                  <td>{fmt.pct(v.r1 as number)}</td>
                  <td className={(v.pass_ltv as boolean) ? "text-good" : "text-bad"}>{fmt.x(v.ltv_multiple as number)}</td>
                  <td className={(v.pass_payback as boolean) ? "text-good" : "text-bad"}>{fmt.pct((v.payback_2p as number) / (v.ad_cost as number))}</td>
                  <td><Badge ok={v.viable as boolean} /></td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-xs text-muted">
            Online payments are {fmt.pct(e.online_share, 1)} of paid value (22% of attempts, but online attempts fail more), so
            the card fee moves c′ by only 0.1 pt.
          </p>
        </Card>
        <Card title="Stress test: do ad students retain like today's students?">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted">
              <tr><th className="py-2">retention discount</th><th>r1</th><th>E</th><th>base ×</th><th>best corner ×</th><th>min price</th></tr>
            </thead>
            <tbody>
              {e.stress.map((s) => (
                <tr key={s.discount} className="border-t border-line tabular-nums">
                  <td className="py-1.5">{fmt.pct(s.discount)}</td>
                  <td>{fmt.pct(s.r1)}</td>
                  <td>{s.expected_periods.toFixed(2)}</td>
                  <td className={s.viable_base ? "text-good" : "text-bad"}>{fmt.x(s.ltv_multiple_base)}</td>
                  <td className={s.viable_best ? "text-good" : "text-bad"}>{fmt.x(s.ltv_multiple_best)}</td>
                  <td>{fmt.dzd(s.p_min_base)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-xs text-muted">Best corner = ad cost 1,500 DZD and 30% commission. Today&apos;s students mostly come through their own teacher; students from ads have no prior bond.</p>
        </Card>
      </div>

      <div className="mt-4"><BootstrapCard /></div>
      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <BundleCard />
        <TailCard />
      </div>

      <Card title="Teacher side" className="mt-4">
        <div className="grid gap-4 text-sm md:grid-cols-3">
          <div><div className="text-xs text-muted">Own student (10% commission)</div><div className="text-xl font-semibold tabular-nums">{fmt.dzd(e.teacher.own_student_ltv)}</div></div>
          <div><div className="text-xs text-muted">Explore student (25% commission)</div><div className="text-xl font-semibold tabular-nums">{fmt.dzd(e.teacher.marketplace_student_ltv)}</div></div>
          <div><div className="text-xs text-muted">Teacher still gains if cannibalised share ≤</div><div className="text-xl font-semibold tabular-nums">{fmt.pct(e.teacher.max_cannibalised_share)}</div></div>
        </div>
        <p className="mt-3 text-sm text-muted">{e.teacher.note}</p>
      </Card>
    </>
  );
}
