import { Card, fmt } from "@/components/ui";
import { evaluation } from "@/lib/data";
import { LearningCurve, CalibrationCurve } from "@/components/charts";

export default function EvaluationSection() {
  const ev = evaluation.evaluation;
  const m = ev.metrics_lgb_oof;
  const t = evaluation.tuning;
  const flag = ev.thresholds.find((x) => x.rule.startsWith("flag"))!;
  return (
    <>
      <div className="mt-4 grid gap-4 lg:grid-cols-3">
        <Card title="Beyond ROC AUC (out-of-fold)">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted"><tr><th className="py-2">metric</th><th>model</th><th>baseline</th></tr></thead>
            <tbody className="tabular-nums">
              <tr className="border-t border-line"><td className="py-1.5">ROC AUC</td><td>{m.roc_auc.toFixed(3)}</td><td>0.500</td></tr>
              <tr className="border-t border-line"><td className="py-1.5">PR AUC</td><td>{m.pr_auc.toFixed(3)}</td><td>{m.pr_auc_baseline.toFixed(3)}</td></tr>
              <tr className="border-t border-line"><td className="py-1.5">Log loss</td><td>{m.log_loss.toFixed(3)}</td><td>{m.log_loss_baseline.toFixed(3)}</td></tr>
              <tr className="border-t border-line"><td className="py-1.5">Brier</td><td>{m.brier.toFixed(3)}</td><td>{m.brier_baseline.toFixed(3)}</td></tr>
            </tbody>
          </table>
          <p className="mt-3 text-xs text-muted">Brier skill score {fmt.pct(m.brier_skill_score)}. Train AUC {ev.train_val_gap.train_mean.toFixed(3)} vs validation {ev.train_val_gap.val_mean.toFixed(3)} (gap {ev.train_val_gap.gap.toFixed(3)}): mild, controlled overfitting.</p>
        </Card>
        <Card title="Learning curve">
          <LearningCurve points={ev.learning_curve.points} />
          <p className="mt-2 text-xs text-muted">Validation AUC flattens with more data: the model is near this data&apos;s ceiling.</p>
        </Card>
        <Card title="Calibration (reliability curve)">
          <CalibrationCurve curve={ev.calibration.curve} />
          <p className="mt-2 text-xs text-muted">OOF Brier: raw {ev.calibration.brier.raw?.toFixed(4)}, Platt {ev.calibration.brier.platt?.toFixed(4)}, isotonic {ev.calibration.brier.isotonic?.toFixed(4)}. Decision: {ev.calibration.decision}.</p>
        </Card>
      </div>
      <div className="mt-4 grid gap-4 lg:grid-cols-2">
        <Card title="Acting on the model: flag the 30% least likely to renew">
          <div className="grid grid-cols-2 gap-2 text-center text-sm tabular-nums">
            <div className="rounded-md bg-good/15 p-3"><div className="text-xs text-muted">flagged, really churned</div><div className="text-xl font-semibold">{flag.tp}</div></div>
            <div className="rounded-md bg-bad/15 p-3"><div className="text-xs text-muted">flagged, would have renewed</div><div className="text-xl font-semibold">{flag.fp}</div></div>
            <div className="rounded-md bg-warn/15 p-3"><div className="text-xs text-muted">churned, not flagged</div><div className="text-xl font-semibold">{flag.fn}</div></div>
            <div className="rounded-md bg-line/60 p-3"><div className="text-xs text-muted">renewed, not flagged</div><div className="text-xl font-semibold">{flag.tn}</div></div>
          </div>
          <p className="mt-3 text-xs text-muted">Precision {fmt.pct(flag.precision)}: 9 in 10 flagged students would really leave. Recall {fmt.pct(flag.recall)} of all leavers. Threshold fixed in advance, not optimised.</p>
        </Card>
        <Card title="AUC by student group">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted"><tr><th className="py-2">group</th><th>students</th><th>renewal</th><th>AUC</th></tr></thead>
            <tbody className="tabular-nums">
              {ev.segments.map((s) => (
                <tr key={s.segment} className="border-t border-line"><td className="py-1.5">{s.segment}</td><td>{s.n}</td><td>{fmt.pct(s.positive_rate)}</td><td>{s.roc_auc.toFixed(3)}</td></tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>
      {t?.nested && (
        <Card title="Hyperparameter tuning, done properly: Optuna inside nested CV" className="mt-4">
          <div className="grid gap-4 text-sm sm:grid-cols-4">
            <div><div className="text-xs text-muted">Optuna-tuned (outer folds)</div><div className="text-xl font-semibold tabular-nums">{t.nested.tuned_mean.toFixed(4)}</div></div>
            <div><div className="text-xs text-muted">Hand-picked (same folds)</div><div className="text-xl font-semibold tabular-nums">{t.nested.current_mean.toFixed(4)}</div></div>
            <div><div className="text-xs text-muted">Paired difference</div><div className="text-xl font-semibold tabular-nums">{t.nested.paired_diff_mean >= 0 ? "+" : ""}{t.nested.paired_diff_mean.toFixed(4)}</div></div>
            <div><div className="text-xs text-muted">Inner best (optimistic)</div><div className="text-xl font-semibold tabular-nums">{t.nested.inner_best_mean.toFixed(4)}</div></div>
          </div>
          <p className="mt-3 text-xs text-muted">Outer loop: 5 stratified folds never seen by the search. Inner: Optuna TPE, 40 trials, 3-fold, median pruning. Decision: {t.decision}.</p>
        </Card>
      )}
    </>
  );
}
