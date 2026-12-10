// Static data produced by src/export_web.py. Validated with zod at build time.
import { z } from "zod";
import verdictRaw from "@/public/data/verdict.json";
import modelRaw from "@/public/data/model.json";
import retentionRaw from "@/public/data/retention.json";
import economicsRaw from "@/public/data/economics.json";
import segmentsRaw from "@/public/data/segments.json";
import actionsRaw from "@/public/data/actions.json";
import robustnessRaw from "@/public/data/robustness.json";
import econometricsRaw from "@/public/data/econometrics.json";
import evaluationRaw from "@/public/data/evaluation.json";

const VerdictSchema = z.object({
  headline: z.string(),
  fix: z.string(),
  kpis: z.object({
    auc: z.number(), auc_std: z.number(), r1: z.number(), expected_periods: z.number(), r_star: z.number(),
    p_min: z.number(), median_price: z.number(), ltv_multiple: z.number(), payback_ratio: z.number(),
    share_viable: z.number(), share_viable_best: z.number(), online_share: z.number(),
    payback_floor_price: z.number(), p_viable_base: z.number(), p_viable_bundle: z.number(),
    bundle_min_price: z.number(), learning_ablation_auc: z.number().nullable(),
  }),
});

const CurveSchema = z.object({
  r: z.array(z.number()), r1: z.number(), r2: z.number(), tail_r: z.number(),
  expected_periods: z.number(), survival: z.array(z.number()),
});

const SegmentCurve = CurveSchema.extend({
  segment: z.string(), value: z.string(), n: z.number(), label_rate: z.number(), median_price: z.number(),
  online_share: z.number(),
});

const RetentionSchema = z.object({
  overall: CurveSchema,
  biased_comparison: CurveSchema,
  km_table: z.array(z.object({
    period: z.number(), at_risk: z.number(), churned: z.number(), retention: z.number(), survival: z.number(),
    ci_low: z.number(), ci_high: z.number(),
  })),
  history: z.array(z.object({ transition: z.number(), n: z.number(), same_sub_lower_bound: z.number(), any_return: z.number() })),
  segments: z.record(z.string(), z.array(SegmentCurve)),
  notes: z.array(z.string()),
});

const GridCell = z.object({
  ad_cost: z.number(), commission: z.number(), ltv_multiple: z.number(), payback_ratio: z.number(),
  viable: z.boolean(), pass_ltv: z.boolean(), pass_payback: z.boolean(),
});

const EconomicsSchema = z.object({
  online_share: z.number(),
  retention: z.object({ r: z.array(z.number()), r1: z.number(), tail_r: z.number(), expected_periods: z.number() }),
  base_overall: z.record(z.string(), z.union([z.number(), z.boolean()])),
  base_by_plan: z.record(z.string(), z.record(z.string(), z.union([z.number(), z.boolean()]))),
  stress: z.array(z.object({
    discount: z.number(), r1: z.number(), expected_periods: z.number(), ltv_multiple_base: z.number(),
    viable_base: z.boolean(), ltv_multiple_best: z.number(), viable_best: z.boolean(), p_min_base: z.number(),
  })),
  teacher: z.object({
    own_student_ltv: z.number(), marketplace_student_ltv: z.number(), max_cannibalised_share: z.number(), note: z.string(),
  }),
  grids: z.record(z.string(), z.array(GridCell)),
  price_hist: z.array(z.object({ duration_months: z.number(), price_dzd: z.number(), n: z.number() })),
  share_students_viable_base: z.number(),
  share_students_viable_best_corner: z.number(),
});

const SegmentsSchema = z.object({
  rows: z.array(z.object({
    segment: z.string(), value: z.string(), n: z.number(), label_rate: z.number(), r1: z.number(),
    expected_periods: z.number(), median_price: z.number(), platform_ltv: z.number(), teacher_ltv: z.number(),
    ltv_multiple: z.number(), payback_ratio: z.number(), viable: z.boolean(), r_star: z.number(),
  })),
});

const Scenario = z.object({
  r1: z.number(), expected_periods: z.number(), ltv_multiple: z.number(), payback_ratio: z.number(),
  viable: z.boolean(), r_star: z.number(), price: z.number().optional(),
});

const ActionsSchema = z.object({
  actions: z.array(z.object({
    id: z.string(), title: z.string(), driver: z.string(), lever: z.string(), what: z.string(),
    closure: z.number(), observed_gap: z.number(), weak_share: z.number(), lift: z.number(), evidence: z.string(),
    naive_lift: z.number(), full_move_lift: z.number(),
    scenario_1m: Scenario,
  })),
  summary: z.object({ total_lift: z.number(), total_naive_lift: z.number(), lift_method: z.string(), scenarios: z.record(z.string(), Scenario), payback_floor_price: z.number() }),
  gaps: z.array(z.object({
    driver: z.string(), feature: z.string(), strong_label: z.string(), weak_label: z.string(),
    strong_rate: z.number(), weak_rate: z.number(), gap: z.number(), weak_share: z.number(),
  })),
});

const ModelSchema = z.object({
  cv: z.string(), final_model: z.string(), final_oof_auc: z.number(), fold_auc: z.array(z.number()),
  auc_mean: z.number(), auc_std: z.number(), roc: z.array(z.object({ fpr: z.number(), tpr: z.number() })),
  shap_top: z.array(z.object({ feature: z.string(), mean_abs_shap: z.number(), direction: z.number().nullable(), group: z.string() })),
  shap_groups: z.array(z.object({ group: z.string(), mean_abs_shap: z.number() })),
  ablation: z.array(z.object({ name: z.string(), auc: z.number(), std: z.number(), delta: z.number() })),
  leakage: z.array(z.string()), n_train: z.number(), n_test: z.number(), positive_rate: z.number(),
});

const Ci = z.tuple([z.number(), z.number()]);
const RobustnessSchema = z.object({
  bootstrap: z.record(z.string(), z.object({
    n: z.number(), price: z.number(), r1_90ci: Ci, expected_periods_90ci: Ci, ltv_multiple_90ci: Ci,
    payback_ratio_90ci: Ci, p_viable: z.number(), p_pass_ltv: z.number(), p_pass_payback: z.number(),
  })),
  tail: z.array(z.object({ tail: z.number(), expected_periods: z.number(), ltv_multiple: z.number(), payback_ratio: z.number(), viable: z.boolean() })),
  bundle: z.object({
    r1_3m: z.number(), expected_periods_3m: z.number(), min_viable_price: z.number(), min_viable_price_rounded: z.number(),
    grid: z.array(z.object({ price: z.number(), discount_vs_3_months: z.number(), ltv_multiple: z.number(), payback_ratio: z.number(), viable: z.boolean(), max_conversion_drop: z.number() })),
  }),
  plan_mix: z.record(z.string(), z.number()),
  quiz: z.object({ cells: z.array(z.object({ completion: z.string(), score: z.string(), rate: z.number(), n: z.number() })), n_quiz_takers: z.number(), stalled_high_scorers_share_of_all: z.number() }),
  n_boot: z.number(), adoption: z.number(),
});

export const verdict = VerdictSchema.parse(verdictRaw);
export const model = ModelSchema.parse(modelRaw);
export const retention = RetentionSchema.parse(retentionRaw);
export const economics = EconomicsSchema.parse(economicsRaw);
export const segments = SegmentsSchema.parse(segmentsRaw);
export const actions = ActionsSchema.parse(actionsRaw);
export const robustness = RobustnessSchema.parse(robustnessRaw);

const Coef = z.object({ variable: z.string(), odds_ratio: z.number(), or_ci_low: z.number(), or_ci_high: z.number(), p_value: z.number() });
const Delong = z.object({ auc_1: z.number(), auc_2: z.number(), diff: z.number(), z: z.number(), p_value: z.number(), auc_1_ci95: z.array(z.number()), model_2: z.string() });
const EconometricsSchema = z.object({
  logit: z.object({ n: z.number(), pseudo_r2_mcfadden: z.number(), llr_stat: z.number(), llr_df: z.number(), llr_p_value: z.number(),
    coefficients: z.array(Coef), vif: z.array(z.object({ variable: z.string(), vif: z.number() })), max_vif: z.number() }),
  interaction: z.object({ n: z.number(),
    interaction: z.object({ coef: z.number(), lr_stat: z.number(), lr_p_value: z.number(), pseudo_r2_without: z.number(), pseudo_r2_with: z.number() }),
    mismatch: z.object({ coef: z.number(), odds_ratio_per_0_1: z.number(), lr_p_value: z.number(), pseudo_r2_with: z.number() }) }),
  gap_tests: z.array(z.object({ segment: z.string(), rate_yes: z.number(), rate_no: z.number(), gap_pts: z.number(), z: z.number(),
    p_value: z.number(), p_holm: z.number(), significant_5pct_holm: z.boolean() })),
  logrank: z.array(z.object({ segment: z.string(), groups: z.number(), test_statistic: z.number(), df: z.number(), p_value: z.number(),
    p_holm: z.number(), significant_5pct_holm: z.boolean() })),
  cox: z.object({ n: z.number(), concordance: z.number(),
    coefficients: z.array(z.object({ variable: z.string(), hazard_ratio: z.number(), hr_ci_low: z.number(), hr_ci_high: z.number(), p_value: z.number() })) }),
  model_comparison: z.object({ final_vs_logit: Delong, final_vs_single_feature: Delong, logit_oof_auc: z.number() }),
  calibration: z.object({ statistic: z.number(), df: z.number(), p_value: z.number(), brier: z.number(),
    table: z.array(z.object({ decile: z.number(), n: z.number(), observed_rate: z.number(), predicted_rate: z.number() })) }),
});
export const econometrics = EconometricsSchema.parse(econometricsRaw);

export type Retention = z.infer<typeof RetentionSchema>;
export type Economics = z.infer<typeof EconomicsSchema>;
export type Model = z.infer<typeof ModelSchema>;
export type Segments = z.infer<typeof SegmentsSchema>;

const EvaluationSchema = z.object({
  evaluation: z.object({
    metrics_lgb_oof: z.object({ roc_auc: z.number(), pr_auc: z.number(), pr_auc_baseline: z.number(), log_loss: z.number(),
      log_loss_baseline: z.number(), brier: z.number(), brier_baseline: z.number(), brier_skill_score: z.number() }),
    thresholds: z.array(z.object({ rule: z.string(), positive_class: z.string(), tp: z.number(), fp: z.number(), fn: z.number(),
      tn: z.number(), precision: z.number(), recall: z.number(), f1: z.number(), flagged_share: z.number() })),
    train_val_gap: z.object({ train_mean: z.number(), val_mean: z.number(), gap: z.number() }),
    learning_curve: z.object({ points: z.array(z.object({ train_size: z.number(), train_auc: z.number(), val_auc: z.number(), val_std: z.number() })) }),
    calibration: z.object({ curve: z.array(z.object({ mean_predicted: z.number(), observed: z.number() })),
      brier: z.record(z.string(), z.number()), decision: z.string() }),
    segments: z.array(z.object({ segment: z.string(), n: z.number(), positive_rate: z.number(), roc_auc: z.number() })),
  }),
  tuning: z.object({
    nested: z.object({ tuned_mean: z.number(), tuned_std: z.number(), current_mean: z.number(), current_std: z.number(),
      inner_best_mean: z.number(), paired_diff_mean: z.number(), paired_diff_std: z.number(), tuned_wins: z.number() }),
    final_search: z.object({ best_params: z.record(z.string(), z.number()), best_inner_cv: z.number(), n_trials: z.number(), pruned: z.number() }),
    decision: z.string(),
  }).partial().optional(),
});
export const evaluation = EvaluationSchema.parse(evaluationRaw);
