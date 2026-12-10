import { Card, PageHeader } from "@/components/ui";
import { FoldBars, GroupLegend, RocChart, ShapBars } from "@/components/charts";
import { model } from "@/lib/data";
import EvaluationSection from "@/components/Evaluation";

const LABEL: Record<string, string> = {
  lgb_full: "LightGBM, top 80 features (final)",
  catboost_full: "CatBoost, top 80 features",
  lgb_minus_renewal_intent: "− renewal intent",
  lgb_minus_payments: "− payments",
  lgb_minus_engagement: "− engagement dynamics",
  lgb_minus_learning: "− learning",
  lgb_minus_cross_room: "− cross-room",
  lgb_minus_context: "− context",
  lgb_no_target_encoding: "− target encoding of ids",
  lgb_all_features: "all 125 features (no selection)",
  lgb_compact_top15: "compact model: top 15 features",
  gam_spline_logit: "spline logistic model (GAM)",
};

export default function ModelPage() {
  return (
    <>
      <PageHeader eyebrow="Part A" title={`Renewal model: OOF ROC AUC ${model.final_oof_auc.toFixed(3)}`}>
        {model.final_model}. Validation: {model.cv}. {model.n_train.toLocaleString()} training students,{" "}
        {(model.positive_rate * 100).toFixed(0)}% renewed. Fold-to-fold noise is ±{model.auc_std.toFixed(3)}, so gains below
        ~0.005 are not real.
      </PageHeader>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card title="ROC curve (out-of-fold)">
          <RocChart roc={model.roc} auc={model.final_oof_auc} />
        </Card>
        <Card title={`AUC per fold (mean ${model.auc_mean.toFixed(4)})`}>
          <FoldBars folds={model.fold_auc} mean={model.auc_mean} />
        </Card>
      </div>

      <div className="mt-4 grid gap-4 lg:grid-cols-5">
        <Card title="What drives renewal: top 15 SHAP features" className="lg:col-span-3">
          <ShapBars rows={model.shap_top} />
          <GroupLegend />
          <p className="mt-3 text-xs text-muted">
            Learning progress in the subscribed room dominates. Higher quiz scores push the prediction <em>down</em>:
            students who already master the content leave.
          </p>
        </Card>
        <Card title="Ablation: AUC without each feature family" className="lg:col-span-2">
          <table className="w-full text-sm">
            <thead className="text-left text-xs text-muted">
              <tr><th className="py-2">model</th><th className="text-right">AUC</th><th className="text-right">Δ</th></tr>
            </thead>
            <tbody>
              {model.ablation.map((a) => (
                <tr key={a.name} className="border-t border-line">
                  <td className="py-1.5 pr-2">{LABEL[a.name] ?? a.name}</td>
                  <td className="text-right tabular-nums">{a.auc.toFixed(4)}</td>
                  <td className={`text-right tabular-nums ${a.delta < -0.005 ? "text-bad" : "text-muted"}`}>
                    {a.name === "lgb_full" ? "—" : (a.delta >= 0 ? "+" : "") + a.delta.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <h3 className="mb-2 mt-6 text-xs font-semibold text-muted">SHAP mass by family</h3>
          {model.shap_groups.map((g) => (
            <div key={g.group} className="flex justify-between border-t border-line py-1 text-sm">
              <span>{g.group.replace("_", " ")}</span>
              <span className="tabular-nums">{g.mean_abs_shap.toFixed(3)}</span>
            </div>
          ))}
        </Card>
      </div>

      <EvaluationSection />

      <Card title="Leakage & preprocessing decisions" className="mt-4">
        <ul className="list-disc space-y-1.5 pl-5 text-sm">
          {model.leakage.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      </Card>
    </>
  );
}
