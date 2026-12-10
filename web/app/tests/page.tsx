import { Badge, Card, Kpi, PageHeader, fmt } from "@/components/ui";
import { econometrics as e } from "@/lib/data";

const p = (x: number) => (x < 0.001 ? x.toExponential(1).replace("e", "×10^") : x.toFixed(3));
const NAME: Record<string, string> = {
  completion_per_10pts: "Completion (+10 pts)",
  took_quiz: "Took a quiz",
  active_last14d: "Active in last 14 days",
  days_since_access_per_7d: "Days since last access (+7)",
  autorenew: "Auto-renew on",
  payment_friction: "Failed/rejected payment",
  completed_renewals: "Completed renewals (+1)",
  plan_3m_or_6m: "3- or 6-month plan",
  price_per_1000dzd: "Price (+1,000 DZD)",
  online_first_payment: "Online first payment",
  mobile_app: "Mobile app user",
  other_rooms: "Other rooms (+1)",
};

export default function TestsPage() {
  const lg = e.logit;
  const it = e.interaction;
  const dl = e.model_comparison.final_vs_logit;
  return (
    <>
      <PageHeader eyebrow="Econometrics" title="Statistical tests behind every claim">
        Logistic regression with robust (HC1) standard errors, likelihood-ratio tests, VIF, two-proportion z-tests with Holm
        correction, log-rank and Cox models for retention, DeLong test for AUCs, and Hosmer–Lemeshow calibration. All tests
        use the {lg.n.toLocaleString()} training students.
      </PageHeader>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Kpi label="Interaction completion × score" value={`p = ${p(it.interaction.lr_p_value)}`} sub={`pseudo-R² ${it.interaction.pseudo_r2_without.toFixed(2)} → ${it.interaction.pseudo_r2_with.toFixed(2)}`} tone="accent" />
        <Kpi label="DeLong: our model vs logit" value={`${dl.auc_1.toFixed(3)} vs ${dl.auc_2.toFixed(3)}`} sub={`p = ${p(dl.p_value)} · 95% CI ${dl.auc_1_ci95[0].toFixed(3)}–${dl.auc_1_ci95[1].toFixed(3)}`} />
        <Kpi label="Hosmer–Lemeshow calibration" value={`p = ${e.calibration.p_value.toFixed(2)}`} sub={`no evidence of miscalibration · Brier ${e.calibration.brier.toFixed(3)}`} tone="good" />
        <Kpi label="Max VIF (multicollinearity)" value={lg.max_vif.toFixed(2)} sub="< 5: no multicollinearity problem" tone="good" />
      </div>

      <Card title={`Logistic regression of renewal (McFadden pseudo-R² ${lg.pseudo_r2_mcfadden.toFixed(3)}, LR test vs null p = ${p(lg.llr_p_value)})`} className="mt-4">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[560px] text-sm">
            <thead className="text-left text-xs text-muted">
              <tr><th className="py-2">driver</th><th>odds ratio</th><th>95% CI</th><th>p-value</th><th>VIF</th><th /></tr>
            </thead>
            <tbody>
              {lg.coefficients.map((c) => (
                <tr key={c.variable} className="border-t border-line tabular-nums">
                  <td className="py-1.5 pr-2">{NAME[c.variable] ?? c.variable}</td>
                  <td className={c.p_value < 0.05 ? (c.odds_ratio > 1 ? "text-good" : "text-bad") : "text-muted"}>{c.odds_ratio.toFixed(2)}</td>
                  <td>{c.or_ci_low.toFixed(2)}–{c.or_ci_high.toFixed(2)}</td>
                  <td>{p(c.p_value)}</td>
                  <td>{lg.vif.find((v) => v.variable === c.variable)?.vif.toFixed(2)}</td>
                  <td><Badge ok={c.p_value < 0.05} yes="significant" no="not significant" /></td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-muted">
          Odds ratio &gt; 1 means more likely to renew, holding the other drivers fixed. Completion, quizzes, recent activity and the
          mobile app matter. Price, plan length, payment channel and cross-room use do not, once engagement is controlled for.
        </p>
      </Card>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card title={`The "diagonal" is real: interaction test (quiz-takers, n = ${it.n.toLocaleString()})`}>
          <dl className="grid grid-cols-2 gap-4 text-sm">
            <div><dt className="text-xs text-muted">completion × score coefficient</dt><dd className="text-lg font-semibold tabular-nums">{it.interaction.coef.toFixed(1)}</dd></div>
            <div><dt className="text-xs text-muted">LR test (1 df)</dt><dd className="text-lg font-semibold tabular-nums">χ² = {it.interaction.lr_stat.toFixed(0)}, p = {p(it.interaction.lr_p_value)}</dd></div>
            <div><dt className="text-xs text-muted">|completion − score| mismatch</dt><dd className="text-lg font-semibold tabular-nums">OR {it.mismatch.odds_ratio_per_0_1.toFixed(2)} per 0.1</dd></div>
            <div><dt className="text-xs text-muted">pseudo-R² without → with interaction</dt><dd className="text-lg font-semibold tabular-nums">{it.interaction.pseudo_r2_without.toFixed(2)} → {it.interaction.pseudo_r2_with.toFixed(2)}</dd></div>
          </dl>
          <p className="mt-3 text-xs text-muted">Each extra 0.1 of mismatch between completion and quiz score multiplies the odds of renewing by {it.mismatch.odds_ratio_per_0_1.toFixed(2)}.</p>
        </Card>
        <Card title="Calibration: predicted vs observed renewal by decile">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted"><tr><th className="py-2">decile</th><th>students</th><th>predicted</th><th>observed</th></tr></thead>
            <tbody>
              {e.calibration.table.map((r) => (
                <tr key={r.decile} className="border-t border-line tabular-nums"><td className="py-1">{r.decile}</td><td>{r.n}</td><td>{fmt.pct(r.predicted_rate)}</td><td>{fmt.pct(r.observed_rate)}</td></tr>
              ))}
            </tbody>
          </table>
          <p className="mt-2 text-xs text-muted">Hosmer–Lemeshow χ² = {e.calibration.statistic.toFixed(2)} on {e.calibration.df} df, p = {e.calibration.p_value.toFixed(2)}.</p>
        </Card>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card title="Segment gaps: two-proportion z-tests (Holm-corrected)">
          <div className="overflow-x-auto">
            <table className="w-full min-w-[480px] text-sm">
              <thead className="text-left text-xs text-muted"><tr><th className="py-2">segment</th><th>gap</th><th>p (Holm)</th><th /></tr></thead>
              <tbody>
                {e.gap_tests.map((g) => (
                  <tr key={g.segment} className="border-t border-line tabular-nums">
                    <td className="py-1.5 pr-2">{g.segment}</td><td>{g.gap_pts > 0 ? "+" : ""}{g.gap_pts.toFixed(1)} pts</td>
                    <td>{p(g.p_holm)}</td><td><Badge ok={g.significant_5pct_holm} yes="significant" no="no" /></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card title="Do retention curves differ by segment? Log-rank tests (Holm-corrected)">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted"><tr><th className="py-2">segment</th><th>χ² (df)</th><th>p (Holm)</th><th /></tr></thead>
            <tbody>
              {e.logrank.map((l) => (
                <tr key={l.segment} className="border-t border-line tabular-nums">
                  <td className="py-1.5">{l.segment.replace("_", " ")}</td><td>{l.test_statistic.toFixed(1)} ({l.df})</td>
                  <td>{p(l.p_holm)}</td><td><Badge ok={l.significant_5pct_holm} yes="differs" no="no difference" /></td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-xs text-muted">Only plan length changes the retention curve significantly. Subject, region, channel and device do not, which is why the business verdict does not depend on them.</p>
        </Card>
      </div>

      <Card title={`Cox proportional hazards: what changes the speed of leaving (concordance ${e.cox.concordance.toFixed(2)})`} className="mt-4">
        <table className="w-full text-sm">
          <thead className="text-left text-xs text-muted"><tr><th className="py-2">covariate</th><th>hazard ratio</th><th>95% CI</th><th>p-value</th></tr></thead>
          <tbody>
            {e.cox.coefficients.map((c) => (
              <tr key={c.variable} className="border-t border-line tabular-nums">
                <td className="py-1.5">{NAME[c.variable] ?? c.variable}</td>
                <td className={c.p_value < 0.05 ? (c.hazard_ratio < 1 ? "text-good" : "text-bad") : "text-muted"}>{c.hazard_ratio.toFixed(2)}</td>
                <td>{c.hr_ci_low.toFixed(2)}–{c.hr_ci_high.toFixed(2)}</td><td>{p(c.p_value)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-3 text-xs text-muted">
          Hazard ratio &lt; 1 means a lower risk of leaving at each period. Longer plans have a higher risk per period (each period is
          longer), which the bundle analysis already accounts for by using the observed 3-month curve. Descriptive: covariates are
          measured at the end of each history.
        </p>
      </Card>
    </>
  );
}
