import Link from "next/link";
import { Card, Kpi, PageHeader, fmt } from "@/components/ui";
import { actions, economics, verdict } from "@/lib/data";

export default function VerdictPage() {
  const k = verdict.kpis;
  const sc = actions.summary.scenarios;
  return (
    <>
      <PageHeader eyebrow="Verdict" title="Paid ads + Explore do not pay back at today's prices and retention">
        {verdict.headline} {verdict.fix}
      </PageHeader>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Kpi label="Model OOF ROC AUC" value={k.auc.toFixed(3)} sub={`fold std ±${k.auc_std.toFixed(3)} · without learning features ${k.learning_ablation_auc?.toFixed(2)}`} tone="accent" />
        <Kpi label="Observed retention r1" value={fmt.pct(k.r1)} sub={`E[periods] = ${k.expected_periods.toFixed(2)}`} />
        <Kpi label="Break-even retention r*" value={fmt.pct(k.r_star)} sub="constant retention for the 3× rule, base case" tone="bad" />
        <Kpi label="Minimum viable price" value={fmt.dzd(k.p_min)} sub={`median paid today: ${fmt.dzd(k.median_price)}`} tone="bad" />
      </div>

      <div className="mt-6 grid gap-4 lg:grid-cols-3">
        <Card title="Base case, median 1-month student" className="lg:col-span-2">
          <dl className="grid grid-cols-2 gap-x-6 gap-y-3 text-sm sm:grid-cols-3">
            <Stat label="Platform lifetime share / ad cost" value={fmt.x(k.ltv_multiple)} need="need 3×" bad={k.ltv_multiple < 3} />
            <Stat label="Paid back in 2 periods" value={fmt.pct(k.payback_ratio)} need="need 100%" bad={k.payback_ratio < 1} />
            <Stat label="Students viable at own price" value={fmt.pct(k.share_viable, 1)} need={`best corner: ${fmt.pct(k.share_viable_best)}`} bad />
            <Stat label="Base case viable in bootstrap" value={fmt.pct(k.p_viable_base)} need={`3-month bundle: ${fmt.pct(k.p_viable_bundle)} of resamples`} bad />
            <Stat label="Payback floor (r1 = 100%)" value={fmt.dzd(k.payback_floor_price)} need="no retention fixes a cheaper plan" bad />
            <Stat label="Cheapest viable 3-month bundle" value={fmt.dzd(k.bundle_min_price)} need={`teacher still gains if ≤ ${fmt.pct(economics.teacher.max_cannibalised_share)} cannibalised`} />
          </dl>
        </Card>
        <Card title="What makes it work">
          <ol className="space-y-3 text-sm">
            <Step n={1} ok={sc.bundle_3m_no_actions.viable}>
              3-month prepaid bundle at {fmt.dzd(sc.bundle_3m_no_actions.price ?? 0)}: {fmt.x(sc.bundle_3m_no_actions.ltv_multiple)} lifetime,{" "}
              {fmt.pct(sc.bundle_3m_no_actions.payback_ratio)} payback
            </Step>
            <Step n={2} ok={sc.bundle_3m_all_actions.viable}>
              + learning-driven retention actions: r1 {fmt.pct(sc.bundle_3m_all_actions.r1)}, {fmt.x(sc.bundle_3m_all_actions.ltv_multiple)}
            </Step>
            <Step n={3} ok={false}>
              Retention actions alone on 1-month plans: {fmt.x(sc.all_actions_1m.ltv_multiple)}, payback {fmt.pct(sc.all_actions_1m.payback_ratio)}
            </Step>
          </ol>
          <Link href="/actions" className="mt-4 inline-block text-sm text-accent hover:underline">
            See the actions →
          </Link>
        </Card>
      </div>
    </>
  );
}

function Stat({ label, value, need, bad }: { label: string; value: string; need?: string; bad?: boolean }) {
  return (
    <div>
      <dt className="text-xs text-muted">{label}</dt>
      <dd className={`mt-0.5 text-lg font-semibold tabular-nums ${bad ? "text-bad" : ""}`}>{value}</dd>
      {need && <dd className="text-xs text-muted">{need}</dd>}
    </div>
  );
}

function Step({ n, ok, children }: { n: number; ok: boolean; children: React.ReactNode }) {
  return (
    <li className="flex gap-3">
      <span
        className={`mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full text-xs font-semibold ${
          ok ? "bg-good/15 text-good" : "bg-bad/15 text-bad"
        }`}
      >
        {n}
      </span>
      <span>{children}</span>
    </li>
  );
}
