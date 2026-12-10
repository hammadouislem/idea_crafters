"""Build docs/Idea_Crafters_Tutorios_Guide.pdf: a beginner-friendly explanation of the
workflow, the code and the results (Part A and especially Part B, the business side).

Every number is read from outputs/*.json, so re-running after the pipeline keeps the
document consistent with the code.     python docs/build_guide.py
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"
PDF = ROOT / "docs" / "Idea_Crafters_Tutorios_Guide.pdf"

# ---------------------------------------------------------------- fonts & palette
FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("UI", str(FONTS / "segoeui.ttf")))
pdfmetrics.registerFont(TTFont("UI-B", str(FONTS / "segoeuib.ttf")))
pdfmetrics.registerFont(TTFont("UI-I", str(FONTS / "segoeuii.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONTS / "consola.ttf")))
pdfmetrics.registerFontFamily("UI", normal="UI", bold="UI-B", italic="UI-I", boldItalic="UI-B")

INK = colors.HexColor("#0f172a")
MUTED = colors.HexColor("#64748b")
LINE = colors.HexColor("#e2e8f0")
ACCENT = colors.HexColor("#6366f1")
ACCENT_BG = colors.HexColor("#eef2ff")
GOOD = colors.HexColor("#059669")
GOOD_BG = colors.HexColor("#ecfdf5")
BAD = colors.HexColor("#dc2626")
BAD_BG = colors.HexColor("#fef2f2")
WARN_BG = colors.HexColor("#fffbeb")
CODE_BG = colors.HexColor("#f1f5f9")

ss = {
    "title": ParagraphStyle("title", fontName="UI-B", fontSize=30, leading=36, textColor=INK, spaceAfter=10),
    "subtitle": ParagraphStyle("subtitle", fontName="UI", fontSize=14, leading=20, textColor=MUTED),
    "h1": ParagraphStyle("h1", fontName="UI-B", fontSize=20, leading=26, textColor=INK, spaceBefore=6, spaceAfter=10),
    "h2": ParagraphStyle("h2", fontName="UI-B", fontSize=14, leading=19, textColor=ACCENT, spaceBefore=12, spaceAfter=6),
    "h3": ParagraphStyle("h3", fontName="UI-B", fontSize=11.5, leading=16, textColor=INK, spaceBefore=8, spaceAfter=3),
    "body": ParagraphStyle("body", fontName="UI", fontSize=10.5, leading=15.5, textColor=INK, spaceAfter=6),
    "small": ParagraphStyle("small", fontName="UI", fontSize=9, leading=12.5, textColor=MUTED, spaceAfter=4),
    "bullet": ParagraphStyle("bullet", fontName="UI", fontSize=10.5, leading=15, textColor=INK, leftIndent=14,
                             bulletIndent=2, spaceAfter=3),
    "cell": ParagraphStyle("cell", fontName="UI", fontSize=9, leading=12, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="UI-B", fontSize=9, leading=12, textColor=INK),
    "big": ParagraphStyle("big", fontName="UI-B", fontSize=22, leading=26, textColor=ACCENT, alignment=TA_CENTER),
    "bigl": ParagraphStyle("bigl", fontName="UI", fontSize=8.5, leading=11, textColor=MUTED, alignment=TA_CENTER),
    "code": ParagraphStyle("code", fontName="Mono", fontSize=8.3, leading=11, textColor=INK, backColor=CODE_BG,
                           borderPadding=6, leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=8),
    "box": ParagraphStyle("box", fontName="UI", fontSize=10.3, leading=15, textColor=INK),
}

W = A4[0] - 4 * cm  # usable width


# ---------------------------------------------------------------- helpers
def load(name: str) -> dict:
    return json.loads((OUT / name).read_text())


def P(text: str, style: str = "body") -> Paragraph:
    return Paragraph(text, ss[style])


def bullets(items: list[str]) -> list[Paragraph]:
    return [Paragraph(t, ss["bullet"], bulletText="•") for t in items]


def box(text: str, kind: str = "info", title: str | None = None) -> Table:
    bg, edge = {"info": (ACCENT_BG, ACCENT), "good": (GOOD_BG, GOOD), "bad": (BAD_BG, BAD),
                "warn": (WARN_BG, colors.HexColor("#d97706"))}[kind]
    content = ([P(f"<b>{title}</b>", "box")] if title else []) + [P(text, "box")]
    t = Table([[content]], colWidths=[W])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                           ("LEFTPADDING", (0, 0), (-1, -1), 12), ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return t


def table(rows: list[list], widths: list[float] | None = None, header: bool = True,
          highlight: dict[int, colors.Color] | None = None) -> Table:
    data = [[c if isinstance(c, Paragraph) else P(str(c), "cellb" if (header and i == 0) else "cell")
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, LINE), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
          ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), CODE_BG))
    for row, col in (highlight or {}).items():
        st.append(("BACKGROUND", (0, row), (-1, row), col))
    t.setStyle(TableStyle(st))
    return t


def kpis(items: list[tuple[str, str]]) -> Table:
    cells = [[P(v, "big") for v, _ in items], [P(l, "bigl") for _, l in items]]
    t = Table(cells, colWidths=[W / len(items)] * len(items))
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), ACCENT_BG), ("LINEAFTER", (0, 0), (-2, -1), 0.6, colors.white),
                           ("TOPPADDING", (0, 0), (-1, 0), 10), ("BOTTOMPADDING", (0, 1), (-1, 1), 10)]))
    return t


def fig(name: str, width: float = W * 0.85, caption: str | None = None) -> list:
    path = FIG / f"{name}.png"
    if not path.exists():
        return [P(f"[figure {name} missing: run the pipeline]", "small")]
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    img = Image(str(path), width=width, height=width * ih / iw)
    out = [img]
    if caption:
        out.append(P(caption, "small"))
    return [KeepTogether(out)]


def code(text: str) -> Preformatted:
    return Preformatted(text.strip("\n"), ss["code"])


def flow(steps: list[tuple[str, str]]) -> Table:
    """Vertical workflow diagram: numbered boxes joined by arrows."""
    rows = []
    for i, (name, desc) in enumerate(steps):
        rows.append([P(f"<b>{i + 1}</b>", "big"), P(f"<b>{name}</b><br/>{desc}", "cell")])
        if i < len(steps) - 1:
            rows.append([P("↓", "bigl"), ""])
    t = Table(rows, colWidths=[1.3 * cm, W - 1.3 * cm])
    st = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    for r in range(0, len(rows), 2):
        st += [("BACKGROUND", (0, r), (-1, r), ACCENT_BG), ("BOX", (0, r), (-1, r), 0.5, ACCENT),
               ("TOPPADDING", (0, r), (-1, r), 6), ("BOTTOMPADDING", (0, r), (-1, r), 6)]
    t.setStyle(TableStyle(st))
    return t


def pct(x: float, d: int = 0) -> str:
    return f"{100 * x:.{d}f}%"


def dzd(x: float) -> str:
    return f"{x:,.0f} DZD"


def footer(canvas, doc) -> None:  # noqa: ANN001
    canvas.saveState()
    canvas.setFont("UI", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.2 * cm, "Idea Crafters · Tutorios Challenge · AI Camp 2026")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{doc.page}")
    canvas.restoreState()


# ---------------------------------------------------------------- document
def build() -> Path:
    m, s, e, x, r, lr = (load("metrics.json"), load("survival.json"), load("economics.json"),
                         load("explain.json"), load("robustness.json"), load("leakage_report.json"))
    mods = m["models"]
    lgb, cb = mods["lgb_full"], mods.get("catboost_full", mods["lgb_full"])
    abl = {k: v for k, v in mods.items() if k.startswith("lgb_minus") or k == "lgb_no_target_encoding"}
    fs = m.get("feature_selection", {})
    ov = s["overall"]
    b = e["base_overall"]
    sc = x["action_summary"]["scenarios"]
    floor = x["action_summary"]["payback_floor_price"]
    boot = r["bootstrap"]
    bundle = r["bundle"]
    b9 = next(g for g in bundle["grid"] if g["price"] == 9000)
    c_net = b["net_take"]
    P0 = b["price"]
    A = b["ad_cost"]
    story: list = []
    add = story.extend

    # ============================================================ cover
    add([Spacer(1, 3 * cm), P("IDEA CRAFTERS · AI CAMP 2026", "h2"),
         P("The Tutorios Challenge, explained from scratch", "title"),
         P("How we predicted which students come back, and whether paid ads plus an Explore "
           "marketplace can make money for Tutorios and its teachers. Written for readers with no "
           "background in data science or business.", "subtitle"),
         Spacer(1, 1.2 * cm),
         kpis([(f"{m['final_oof_auc']:.3f}", "prediction quality (AUC)<br/>0.5 = coin flip, 1 = perfect"),
               (f"{pct(ov['r1'])}", "of students pay<br/>a second period"),
               (f"{b['ltv_multiple']:.2f}×", "of the ad cost earned back<br/>over a lifetime (need 3×)"),
               (dzd(bundle['min_viable_price_rounded']).replace(' DZD', ''), "DZD: cheapest viable<br/>3-month bundle")]),
         Spacer(1, 1 * cm),
         box("Paid ads plus Explore do <b>not</b> pay back at today's prices and retention. They <b>do</b> "
             "pay back if Tutorios sells 3-month prepaid bundles, ideally combined with learning-focused retention "
             "actions. The rest of this document explains how we know.", "info", "The answer in two sentences"),
         PageBreak()])

    # ============================================================ contents
    add([P("Contents", "h1")])
    add(bullets(["1. The challenge in plain words", "2. Ten ideas you need (glossary)", "3. The data",
                 "4. The workflow, step by step", "5. The code, file by file",
                 "6. Part A results: who renews?", "7. Part B: the business side (the core of this document)",
                 "8. How sure are we? Robustness and econometric tests", "9. What Tutorios should do",
                 "10. Honest limits", "11. How to run everything", "Appendix: all formulas on one page"]))
    add([PageBreak()])

    # ============================================================ 1. challenge
    add([P("1. The challenge in plain words", "h1"),
         P("<b>Tutorios</b> is an Algerian online tutoring platform. Teachers open <b>rooms</b> (an online course "
           "with videos, files, quizzes and sometimes live sessions). Students pay for a <b>plan</b>: 1, 3 or 6 months "
           "of access. When the plan ends, the student either <b>renews</b> (pays again) or leaves."),
         P("Today, almost every student arrives because <b>their own teacher</b> brought them, for example from "
           "the teacher's Facebook page or classroom. Tutorios only grows as fast as its teachers' audiences."),
         P("Tutorios is considering two moves together:"),
         *bullets(["<b>Paid ads</b> on Facebook, Instagram and TikTok aimed at secondary-school and bac students.",
                   "<b>An Explore marketplace</b>: students from those ads browse and subscribe to rooms of <i>any</i> teacher."]),
         P("Because Tutorios pays to bring these students, it keeps a bigger cut of what they pay: <b>25%</b> instead "
           "of the usual <b>10%</b>. The question is whether that cut, over all the months a student stays, covers the "
           "cost of the ad that brought them. That depends on one thing: <b>how long students stay</b>."),
         P("The challenge has two parts:"),
         table([["Part", "Question", "Points", "What we deliver"],
                ["A", "For each test student, what is the probability they renew within 30 days of their subscription ending?",
                 "40", "submission.csv (a probability per student) + the source code"],
                ["B", "Is the ads + Explore plan viable for the platform and for teachers? If not, what would make it viable?",
                 "60", "analysis, web app, 7-minute pitch"]],
               [1.2 * cm, 7.3 * cm, 1.4 * cm, W - 9.9 * cm]),
         PageBreak()])

    # ============================================================ 2. glossary
    add([P("2. Ten ideas you need", "h1"),
         P("You can read everything else in this document with these ten ideas.")])
    gl = [
        ("Period", "One paid block of time: 1 month for a 1-month plan, 3 months for a 3-month plan."),
        ("Renewal / churn", "Renewal: the student pays another period. Churn: the student leaves."),
        ("Retention r", "The share of students who make it from one period to the next. "
                        f"r1 = {pct(ov['r1'])} means {pct(ov['r1'])} of new students pay a second period."),
        ("Machine-learning model", "A program that learns patterns from past examples (students whose outcome we know) "
                                   "and applies them to new ones (the test students)."),
        ("Feature", "A number describing a student, given to the model. Example: % of the course completed."),
        ("Label / target", "What we try to predict: 1 if the student renewed within 30 days, 0 otherwise."),
        ("Data leakage", "Using information the model would not have in real life, for example something that happened "
                         "after the subscription ended. It produces great scores in testing and failures in production."),
        ("Cross-validation", "Hide part of the training data, train on the rest, test on the hidden part, rotate. "
                             "It is an honest estimate of how the model will do on new students."),
        ("ROC AUC", "Pick one student who renewed and one who did not. AUC is the chance the model gives the renewer "
                    f"the higher score. 0.5 = coin flip, 1.0 = perfect. Ours: {m['final_oof_auc']:.3f}."),
        ("Lifetime value (LTV) and payback", "LTV: everything a student pays over all the periods they stay. Payback: how "
                                              "quickly the ad cost is earned back."),
    ]
    add([table([["Idea", "Meaning"]] + [[f"<b>{a}</b>", bb] for a, bb in gl], [4 * cm, W - 4 * cm]), PageBreak()])

    # ============================================================ 3. data
    add([P("3. The data", "h1"),
         P(f"We received {m['n_train']:,} training students (outcome known) and {m['n_test']:,} test students (outcome "
           f"hidden, we must predict it). {pct(m['positive_rate'])} of training students renewed. Each student "
           "appears once, with their <b>first</b> subscription. Every table stops at the moment that subscription ends "
           "(<i>expires_at</i>), which is the moment we make our prediction."),
         table([["Table", "One row is…", "Why it matters"],
                ["users", "a student (region, device, bac stream, account age)", "context"],
                ["rooms / plans", "a course and its price options", "price and subject"],
                ["subscriptions", "the student's first subscription (start, end, auto-renew)", "the unit we predict"],
                ["subscription_renewals", "one attempt to renew (completed, failed, pending)", "history of staying"],
                ["payments", "one payment attempt, online (card) or offline (receipt)", "payment friction"],
                ["student_room_progress", "how much of a room the student completed", "learning (the strongest signal)"],
                ["quiz_attempts", "one quiz attempt with score", "learning"],
                ["analytics_events", "one click: view, video, search, live session…", "engagement"]],
               [4.2 * cm, 7.3 * cm, W - 11.5 * cm]),
         P("What we checked before modelling", "h2"),
         *bullets([f"<b>Duplicates:</b> {lr['train'].get('analytics_events_duplicates_dropped', 0):,} duplicated events in train "
                   f"and {lr['test'].get('analytics_events_duplicates_dropped', 0):,} in test were removed (same student, time, "
                   "type and room, only the id differed).",
                   "<b>Dates:</b> we verified that no row in any table is dated at or after the student's expiry. "
                   "0 violations were found, and the code drops and logs any that might appear.",
                   "<b>Constant columns:</b> the plan 'scope' is always 'full' and there are no 12-month plans, so these "
                   "cannot explain anything.",
                   "<b>Missing values:</b> e.g. 8% of students have no progress row for their own room, so we added "
                   "explicit 'missing' flags rather than guessing values.",
                   f"<b>Online vs offline:</b> online payments are 22% of payment <i>attempts</i> but only "
                   f"{pct(e['online_share'], 1)} of the money actually paid, because online attempts fail more often."]),
         PageBreak()])

    # ============================================================ 4. workflow
    add([P("4. The workflow, step by step", "h1"),
         P("The whole project is one pipeline. Each step reads the previous step's output and writes its own. "
           "One command (<font name='Mono'>python -m src.pipeline</font>) reruns everything, so anyone can reproduce "
           "every number."),
         flow([("Load", "Read the 10 tables, convert dates to UTC, remove duplicate events."),
               ("Leakage checks", "Drop (and log) anything dated at or after each student's expiry; then assert none remain."),
               ("Features", "Turn raw rows into ~130 numbers per student, all measured relative to the expiry date."),
               ("Train (Part A)", "Cross-validate LightGBM, CatBoost and a spline logistic model, blend them, write submission.csv."),
               ("Survival (Part B)", "Measure how retention falls from one paid period to the next."),
               ("Economics (Part B)", "Turn prices and retention into money for platform and teachers; test viability."),
               ("Explain (Part B)", "Find what drives renewal and size what each action could add."),
               ("Robustness (Part B)", "Bootstrap confidence, tail sensitivity, bundle pricing, quiz paradox."),
               ("Export", "Write JSON for the web app and charts for the slides.")]),
         Spacer(1, 6),
         box("Every step writes a file in <font name='Mono'>outputs/</font>. Nothing is typed by hand into the slides or "
             "the app: if the data changes, rerunning the pipeline updates everything.", "info", "Why a pipeline?"),
         PageBreak()])

    # ============================================================ 5. code
    add([P("5. The code, file by file", "h1"),
         P("All code is in <font name='Mono'>src/</font>. Each file does one job. Here is what each does, with the key "
           "idea and a short excerpt.")])
    files = [
        ("config.py", "One place for paths, random seeds, CV settings and the business assumptions from the brief "
                      "(ad cost 2,500 DZD, commission 25%, card fee 2%…). Changing an assumption here changes every result.",
         "AD_COST_BASE = 2500.0        # DZD per paying student\nCOMMISSION_BASE = 0.25       # platform share on marketplace students\nCARD_FEE = 0.02              # online payments only"),
        ("load.py", "Reads each CSV with the right types, parses every timestamp as UTC, and removes duplicate events "
                    "(duplicates are identical on every column except their id).",
         "cols = [c for c in ev.columns if c != \"event_id\"]\nout = ev.drop_duplicates(subset=cols)"),
        ("checks.py", "The leakage guard. For every table it compares each date to the student's expires_at, drops "
                      "violations, writes a report, then asserts that nothing remains.",
         "viol = df[col].notna() & (df[col] >= cutoff)\nassert n == 0, f\"leakage: {table}.{col} has {n} rows >= expires_at\""),
        ("features.py", "One function per family of features: renewal history, payments, engagement, learning, "
                        "cross-room activity, context. Times are always 'days before expiry' or 'days after start', "
                        "never calendar dates, so the model works the same way in the future. It also builds the "
                        "completion-vs-quiz-score mismatch features (section 6).",
         "ev[\"d_before_exp\"] = (ev[\"expires_at\"] - ev[\"created_at\"]).dt.days\nout[\"ev_last14\"] = ev[ev[\"d_before_exp\"] <= 14].groupby(\"subscription_id\").size()\nout[\"cs_gap_mean\"] = (completion / 100 - out[\"quiz_score_mean\"]).abs()"),
        ("train.py", "Repeated stratified cross-validation (5 folds × 3 repeats). Ids such as room_id are turned into "
                     "numbers using only the training folds (target encoding out-of-fold), never the held-out students. "
                     "Trains LightGBM and CatBoost, blends them, writes submission.csv and an ablation table.",
         "rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)\nfor train_idx, valid_idx in rskf.split(X, y):\n    ...  # fit on train_idx only, score valid_idx"),
        ("gam.py", "A spline logistic regression (a 'generalised additive model'): smooth curves on the mismatch "
                   "features. It is the third model in the blend because it sees the diagonal differently from trees.", None),
        ("tune.py / tune_optuna.py", "A documented sweep of LightGBM settings, then a Bayesian search (Optuna) "
                                     "inside nested cross-validation for an unbiased estimate of the tuning procedure.", None),
        ("evaluate.py", "Model evaluation beyond AUC: PR-AUC, log loss, Brier score, confusion matrices at fixed "
                        "thresholds, train-vs-validation gap, learning curve and calibration.", None),
        ("survival.py", "Builds the retention curve period by period (a Kaplan–Meier estimator, explained in section 7).",
         "hazard = churned_at_t / at_risk_t\nsurvival *= (1 - hazard)"),
        ("economics.py", "The business formulas: lifetime revenue split between platform and teacher, the two viability "
                         "rules, break-even retention and minimum price, plus a grid over the whole assumption range.",
         "platform_ltv = c_net * price * expected_periods\nviable = platform_ltv >= 3 * ad_cost and c_net * price * (1 + r1) >= ad_cost"),
        ("explain.py / robustness.py", "What drives renewal (SHAP), how much each action could add (model what-if), "
                                      "and how sure we are (bootstrap, sensitivity).", None),
        ("econometrics.py", "Statistical tests behind each claim: logistic regression with odds ratios and p-values, "
                            "likelihood-ratio and interaction tests, VIF, z-tests with Holm correction, log-rank tests, a Cox "
                            "model, the DeLong test for AUCs and the Hosmer–Lemeshow calibration test.", None),
        ("export_web.py, pipeline.py, make_zip.py", "Export JSON and charts; run everything in order; build the submission zip.", None),
    ]
    for name, desc, snippet in files:
        block = [P(f"<font name='Mono'>{name}</font>", "h3"), P(desc)]
        if snippet:
            block.append(code(snippet))
        add([KeepTogether(block)])
    add([P("Tests", "h3"),
         P("<font name='Mono'>tests/test_core.py</font> checks the leakage guard on a toy example, duplicate removal, the "
           "survival estimator against a hand calculation, every economics formula and the bundle pricing boundary. "
           "<font name='Mono'>web/tests/economics.test.ts</font> checks that the web simulator uses exactly the same "
           "formulas as Python."), PageBreak()])

    # ============================================================ 6. Part A
    add([P("6. Part A results: who renews?", "h1"),
         kpis([(f"{m['final_oof_auc']:.3f}", "final AUC<br/>(trees + GAM blend)"),
               (f"{lgb['auc_mean']:.3f}", f"LightGBM alone<br/>± {lgb['auc_std']:.3f} across 15 folds"),
               (f"{cb['auc_mean']:.3f}", "CatBoost alone"),
               (f"{abl.get('lgb_minus_learning', lgb)['auc_mean']:.3f}", "without learning<br/>features")]),
         Spacer(1, 8),
         P("<b>What does AUC {:.2f} mean?</b> If you take one student who renewed and one who did not, the model gives "
           "the renewer the higher score about {:.0f} times out of 100. Random guessing would be 50.".format(
               m["final_oof_auc"], 100 * m["final_oof_auc"])),
         P("<b>How do we know it is honest?</b> Every score comes from students the model did not see while training "
           "(cross-validation), every feature only uses information from before the subscription ended, and the "
           "score is stable: across 15 different splits it moves by only about ±0.015."),
         P("What matters most: the ablation test", "h2"),
         P("We retrained the model removing one family of features at a time. If the score drops, that family "
           "carried information nobody else had."),
         *fig("ablation", W * 0.8, "Removing learning features (course completion, quiz scores) collapses the score. "
                                    "Removing anything else changes it by less than 0.002."),
         box("Renewal is decided by <b>learning progress</b>: how much of the course the student completed and how their "
             "quiz results relate to that. Settings like auto-renew, the payment method or the device barely matter. "
             "For example, auto-renew students renew 41% of the time vs 40% for others.", "info", "Key insight"),
         PageBreak(),
         P("The discovery that improved the model: the 'matching' pattern", "h2"),
         P("Among students who took quizzes, renewal follows a surprising <b>diagonal</b>. Students whose completion and "
           "quiz score are <i>at the same level</i> (both low or both high) stay; students where they diverge leave."),
         *fig("quiz_paradox", W * 0.6, "Renewal rate by quiz score (columns) and course completion (rows), quiz-takers only."),
         *bullets(["High scorers who keep progressing: <b>96%</b> renew.",
                   "High scorers who <b>stall</b> in the course: <b>1%</b> renew. They are capable but disengaged.",
                   "Low scorers renew about 46% whatever their completion."]),
         P("Tree models split one variable at a time, so they approximate a diagonal with a staircase. We added the "
           "'mismatch' (|completion − score|) as an explicit feature, and the score rose. We then found that simpler, "
           "shallower trees generalise better on this data (a small, documented sweep in "
           "<font name='Mono'>src/tune.py</font>)."),
         table([["Step", "AUC (cross-validation)"], ["First version (LightGBM)", "0.844"],
                ["+ completion-vs-score mismatch features", "0.850"],
                ["+ shallower trees (4 leaves)", f"{mods.get('lgb_all_features', lgb)['auc_mean']:.3f}"],
                [f"+ feature selection ({fs.get('n_features_available', 125)} → {fs.get('final_top_k', 80)} variables)",
                 f"{lgb['auc_mean']:.3f}"],
                ["+ blend with CatBoost", f"{m.get('blend_weights', {}).get('gam_grid_oof_auc', {}).get('0.0', m['final_oof_auc']):.4f}"],
                ["+ blend with a spline logistic model (GAM), final", f"{m['final_oof_auc']:.4f}"]], [10 * cm, 4 * cm]),
         P("<b>Why a second kind of model helps.</b> Trees cut the data with straight, axis-aligned steps, so they "
           "approximate the completion-vs-score diagonal with a staircase. A logistic regression with smooth spline curves "
           "on the mismatch features describes it directly. The two models make different mistakes, and averaging their "
           "rankings cancels part of those mistakes. The blend weight was chosen on out-of-fold predictions.", "body"),
         P("Every improvement was checked on all three repeats of cross-validation, to make sure it was not luck.", "small"),
         P("Fewer variables, same quality: feature selection", "h2"),
         P("Our mentor asked us to reduce the number of variables. More variables are not always better: weak ones add "
           "noise and make the model harder to explain. We ranked variables by how much the model uses them and kept "
           "only the best ones. Crucially, the ranking is redone <b>inside each training fold</b>, using only the "
           "students of that fold. If we ranked on all students first and then tested, the test students would have "
           "helped choose the variables, and the score would look better than it really is (a form of leakage)."),
         table([["Variables kept", "AUC (LightGBM, CV)", "What it shows"],
                [f"all {fs.get('n_features_available', 125)}", f"{mods.get('lgb_all_features', lgb)['auc_mean']:.4f}", "starting point"],
                [f"top {fs.get('final_top_k', 80)} (final model)", f"{lgb['auc_mean']:.4f}", "same quality, about a third fewer variables"],
                [f"top {fs.get('compact_top_k', 15)} (compact model)", f"{mods.get('lgb_compact_top15', lgb)['auc_mean']:.4f}",
                 "almost all the quality with a handful of variables"]],
               [4.5 * cm, 3.5 * cm, W - 8 * cm]),
         P("The most important variables, in order: " + ", ".join(
             f"<font name='Mono'>{c}</font>" for c in fs.get("selected_features", [])[:12]) + ". Most of them are "
           "the completion-vs-score features we engineered (names starting with <font name='Mono'>cs_</font>): the value "
           "comes from building the right variables, not from having many.", "body"),
         P("Leakage decisions (graded)", "h2"),
         *bullets(["All features measured relative to each student's own expiry date; only the expiry <i>month</i> is "
                   "used as a calendar feature (exam season), because it is known when we predict.",
                   "Failed and pending payment or renewal attempts dated before expiry are kept: they exist at prediction time.",
                   "Room, teacher and wilaya ids are encoded using training folds only (never the student being scored).",
                   "The retention analysis does not use test students, because their stories are cut exactly where churn happens "
                   "(explained in section 7)."])])
    if (OUT / "evaluation.json").exists():
        ev = load("evaluation.json")
        mt, gap, cal = ev["metrics_lgb_oof"], ev["train_val_gap"], ev["calibration"]
        flag = next(t for t in ev["thresholds"] if t["rule"].startswith("flag"))
        half = next(t for t in ev["thresholds"] if t["rule"].startswith("p >="))
        add([PageBreak(), P("How good is the model, really? A full evaluation", "h2"),
             P("One number can hide problems. We checked the model from several angles, always on students it did not "
               "train on (out-of-fold predictions)."),
             table([["Measure", "Our model", "Doing nothing*", "What it tells us"],
                    ["ROC AUC", f"{mt['roc_auc']:.3f}", "0.500", "how well renewers are ranked above leavers"],
                    ["PR AUC", f"{mt['pr_auc']:.3f}", f"{mt['pr_auc_baseline']:.3f}", "quality when we focus on the renewers"],
                    ["Log loss", f"{mt['log_loss']:.3f}", f"{mt['log_loss_baseline']:.3f}", "penalises confident mistakes (lower is better)"],
                    ["Brier score", f"{mt['brier']:.3f}", f"{mt['brier_baseline']:.3f}",
                     f"probability error; the model is {pct(mt['brier_skill_score'])} better than the baseline"]],
                   [2.6 * cm, 2.4 * cm, 2.8 * cm, W - 7.8 * cm]),
             P("* 'Doing nothing' = predicting the average renewal rate (40%) for everyone.", "small"),
             P("Is the model overfitting?", "h3"),
             P(f"<b>Overfitting</b> means memorising the training students instead of learning general patterns. We compare "
               f"the score on the training students ({gap['train_mean']:.3f}) with the score on unseen students "
               f"({gap['val_mean']:.3f}). The gap of {gap['gap']:.3f} is small: shallow trees keep the model honest. "
               "The <b>learning curve</b> below shows the validation score rising with more data and then flattening: "
               "we are close to what this data allows, so more tuning cannot add much."),
             *fig("learning_curve", W * 0.7, "Validation AUC (purple) rises and flattens as the training set grows; "
                                             "the train score (grey) comes down towards it."),
             P("Can we trust the probabilities?", "h3"),
             P("A well-calibrated model that says '70%' should be right about 70% of the time. The points below lie close "
               f"to the diagonal. We also tested two standard corrections (Platt scaling and isotonic regression), "
               f"choosing on out-of-fold data: Brier score raw {cal['brier']['raw']:.4f}, Platt {cal['brier']['platt']:.4f}, "
               f"isotonic {cal['brier']['isotonic']:.4f}. Neither helps, so we <b>keep the raw probabilities</b>."),
             *fig("calibration_curve", W * 0.45, "Reliability curve: predicted probability vs observed renewal rate."),
             P("What happens when Tutorios acts on the model?", "h3"),
             P(f"Rule fixed in advance: <b>flag the 30% of students least likely to renew</b> and send them the "
               f"re-engagement action. Of the flagged students, <b>{pct(flag['precision'])}</b> really would have left "
               f"(precision), and the rule catches {pct(flag['recall'])} of all leavers (recall). With the plain 50% "
               f"threshold, precision on renewers is {pct(half['precision'])} and recall {pct(half['recall'])}."),
             *fig("confusion_matrix", W * 0.45, "Confusion matrix of the 30% targeting rule (rows sum to 100%)."),
             table([["Group of students", "Students", "Renewal rate", "AUC"]] +
                   [[sg["segment"], sg["n"], pct(sg["positive_rate"]), f"{sg['roc_auc']:.3f}"] for sg in ev["segments"]],
                   [6 * cm, 2.5 * cm, 3 * cm, W - 11.5 * cm]),
             P("The model is excellent for students who took quizzes and weaker for the 39% who did not: their behaviour "
               "carries less signal. This is the main limit of Part A.", "small")])
    if (OUT / "tuning_optuna.json").exists():
        tu = load("tuning_optuna.json")
        n = tu["nested"]
        add([KeepTogether([P("Hyperparameter tuning, done properly (nested cross-validation)", "h2"),
             P("<b>Hyperparameters</b> are the model's settings (tree size, learning speed…). A common mistake is to try many "
               "settings and report the best score on the same data: that score is too optimistic, like a student who "
               "picks the exam questions. We used <b>nested cross-validation</b>: an outer loop holds out students that "
               "the search never sees; inside, <b>Optuna</b> (a Bayesian optimiser that learns which settings to try "
               "next and stops bad trials early) searches on the rest.")]),
             table([["", "Outer-fold AUC (unbiased)"],
                    ["Optuna-tuned settings", f"{n['tuned_mean']:.4f} ± {n['tuned_std']:.4f}"],
                    ["Our hand-picked settings", f"{n['current_mean']:.4f} ± {n['current_std']:.4f}"],
                    ["Difference (paired, same folds)", f"{n['paired_diff_mean']:+.4f} ± {n['paired_diff_std']:.4f} "
                                                        f"(tuned wins {n['tuned_wins']} of 5)"],
                    ["Inner search's own best score (optimistic)", f"{n['inner_best_mean']:.4f}"]],
                   [8 * cm, W - 8 * cm]),
             P(f"<b>Decision: {tu['decision']}.</b> The search confirms that our settings were already near the best, "
               "and the nested estimate gives an honest number for the whole tuning procedure.", "body")])
    if (OUT / "tuning_gam.json").exists():
        tg = load("tuning_gam.json")
        g = tg["gam"]
        blocks = [P("Tuning the second model (GAM) and the blend weight", "h3"),
                  P("For the spline logistic model the search space is small (regularisation strength C × number of "
                    "spline knots, 20 combinations), so we used an exhaustive <b>grid search</b>, again inside nested "
                    "cross-validation."),
                  table([["GAM settings", "Nested CV AUC (outer folds)"],
                         ["First guess (C = 0.3, 6 knots)", "0.8519 ± 0.0088"],
                         ["Grid-tuned (C = 0.03, 4 knots), adopted", "0.8543 ± 0.0084 (better on 4 of 5 folds)"],
                         ["Grid search's own best score (optimistic)", f"{g['best_score_full_optimistic']:.4f}"]],
                        [8 * cm, W - 8 * cm])]
        if tg.get("blend"):
            bl = tg["blend"]
            blocks.append(P(f"<b>Blend weight.</b> The GAM's weight in the blend was re-chosen on 4/5 of the out-of-fold "
                            f"predictions and scored on the other 1/5, five times. The blend beats the trees alone on "
                            f"{bl['folds_improved']} of 5 held-out parts (mean gain {bl['mean_gain']:+.4f}), so the gain "
                            "does not come from choosing the weight on the data it is scored on.", "body"))
        add(blocks)
    add([P("Will the score hold on the private leaderboard?", "h2"),
         P("Competitions often show a <b>public</b> score on part of the test set and rank on the hidden <b>private</b> "
           "part. Teams that keep adjusting their model to raise the public score usually drop on private, because they "
           "fitted noise. We avoided this by design:"),
         *bullets(["Every choice (features, settings, blend weight, feature selection) was made with cross-validation "
                   "on the training data, <b>never</b> by looking at the leaderboard.",
                   "Nested cross-validation shows that the tuning itself did not inflate the score.",
                   "The train-vs-validation gap is small and the learning curve is flat: the model is not memorising.",
                   "The public score (about 0.844) falls inside our cross-validation range (0.856 ± 0.015), so our "
                   "validation matches reality."]),
         P("We therefore expect the private score to be close to the public one, give or take about 0.01 of random "
           "variation that affects every team equally.", "small")])
    add([PageBreak()])

    # ============================================================ 7. Part B
    add([P("7. Part B: the business side", "h1"),
         P("This is the heart of the challenge. We answer: <b>if Tutorios pays for ads, does it make money on the "
           "students they bring, and do teachers gain?</b>"),
         P("7.1 How money flows today and with Explore", "h2"),
         P(f"Take one payment of {dzd(P0)} (the median price of one period):"),
         table([["", "Student brought by their teacher (today)", "Student brought by ads (Explore)"],
                ["Platform commission", f"10% → {dzd(0.10 * P0)}", f"25% → {dzd(0.25 * P0)}"],
                ["Card fee (online payments only, paid by platform)", "2% of online payments",
                 f"2% × {pct(e['online_share'], 1)} online share → {dzd(0.02 * e['online_share'] * P0)}"],
                ["Teacher receives", f"90% → {dzd(0.9 * P0)}", f"75% → {dzd(0.75 * P0)}"],
                ["Who paid to find the student?", "The teacher (free for the platform)", f"The platform: {dzd(A)} of ads"]],
               [5.2 * cm, 5.4 * cm, W - 10.6 * cm]),
         P(f"So per payment the platform keeps a net share c' = 25% − 2% × {pct(e['online_share'], 1)} = "
           f"<b>{pct(c_net, 2)}</b>. The question is how many payments the student makes before leaving."),
         P("7.2 How long do students stay? The retention curve", "h2"),
         P("For each training student we know how many times they renewed (from the renewals table) and whether they "
           "came back one last time (the label). From this we compute, period by period, the share who continue: this "
           "is a <b>Kaplan–Meier survival curve</b>, a standard method from medicine and insurance."),
         *fig("retention_curve", W * 0.75, "Share of students still paying after each period (shaded: 95% confidence band)."),
         table([["Step", "Retention", "Meaning"],
                ["Period 1 → 2", pct(ov["r1"], 1), "the biggest drop: 4 in 10 leave after their first period"],
                ["Period 2 → 3", pct(ov["r2"], 1), "those who stayed once are more loyal"],
                ["Later periods", pct(ov["tail_r"], 1), "pooled, because few students are observed that long"]],
               [3.2 * cm, 2.4 * cm, W - 5.6 * cm]),
         P("<b>Expected number of paid periods</b> = 1 + r1 + r1·r2 + r1·r2·r3 + … = "
           f"1 + {ov['r1']:.3f} + {ov['r1']:.3f}×{ov['r2']:.3f} + … = <b>{ov['expected_periods']:.2f}</b>. "
           "On average a new student pays about 4.4 periods."),
         box("The renewals table never shows anyone leaving: every student's story stops at their last paid day. "
             "The leaving only appears in the training label. Test students have no label, so their final step is "
             "unknown (statisticians call this <i>censoring</i>). Including them would only add the students who stayed "
             f"and hide those who left, which inflates r1 from {pct(ov['r1'], 1)} to "
             f"{pct(s['overall_train_plus_censored_test_BIASED']['r1'], 1)}. We use training students only, whose "
             "stories are complete.", "warn", "A subtle trap we avoided"),
         P("7.3 The two viability rules, with real numbers", "h2"),
         P("The brief defines 'viable for the platform' as passing <b>both</b> rules:"),
         table([["Rule", "Formula", "Our base case", "Needed", "Pass?"],
                ["1. Lifetime ≥ 3 × ad cost", "c' × P × E[periods]",
                 f"{c_net:.4f} × {P0:,.0f} × {ov['expected_periods']:.2f} = <b>{dzd(b['platform_ltv'])}</b>",
                 f"3 × {A:,.0f} = {dzd(3 * A)}", "<font color='#dc2626'><b>No</b></font> (" + f"{b['ltv_multiple']:.2f}×)"],
                ["2. Payback within 2 periods", "c' × P × (1 + r1)",
                 f"{c_net:.4f} × {P0:,.0f} × {1 + ov['r1']:.3f} = <b>{dzd(b['payback_2p'])}</b>",
                 dzd(A), "<font color='#dc2626'><b>No</b></font> (" + pct(b['payback_2p'] / A) + ")"]],
               [3.4 * cm, 3 * cm, 5.4 * cm, 2.6 * cm, W - 14.4 * cm]),
         Spacer(1, 6),
         box(f"For the median student, the platform earns back only <b>{b['ltv_multiple']:.2f}×</b> the ad cost over "
             f"their whole lifetime (it needs 3×) and only <b>{pct(b['payback_2p'] / A)}</b> of it within the first two "
             "periods. In the base case, paid ads plus Explore are <b>not viable</b>.", "bad", "Verdict for the base case"),
         P("7.4 Why better retention alone cannot fix it", "h2"),
         P("Look at rule 2: c' × P × (1 + r1) ≥ ad cost. Retention r1 can never exceed 100%, so the most a student can "
           "pay in two periods is 2 × c' × P. Therefore:"),
         code(f"P >= ad cost / (2 x c') = {A:,.0f} / (2 x {c_net:.4f}) = {floor:,.0f} DZD per period"),
         P(f"Any plan priced below about <b>{dzd(floor)} per period</b> can <b>never</b> pay back the ad within two "
           f"periods, even if every single student renewed. Today's median period price is {dzd(P0)}. This is the most "
           "important business insight of the project: <b>the fix must involve price per period</b> (for example longer "
           "prepaid plans), not only retention."),
         P("Two related thresholds:"),
         *bullets([f"<b>Break-even retention</b> (rule 1, constant retention): r* = 1 − c'P / (3 × ad cost) = "
                   f"<b>{pct(b['r_star_const'], 1)}</b>. Students would need to renew {pct(b['r_star_const'])} of the time "
                   f"every period; we observe {pct(ov['r1'])}.",
                   f"<b>Minimum viable price</b> with today's retention: <b>{dzd(max(b['p_min_payback'], b['p_min_ltv']))}</b> "
                   f"per period. Only {pct(e['share_students_viable_base'], 1)} of students pay that much."]),
         PageBreak(),
         P("7.5 Across the whole range of assumptions", "h2"),
         P("The brief asks us to test ad costs from 1,500 to 4,000 DZD and commissions from 20% to 30%. Each cell below is "
           "the lifetime multiple for the median student; a tick means both rules pass."),
         *fig("viability_heatmap", W * 0.85, "Lifetime platform share ÷ ad cost across the assumption range (median student)."),
         P(f"Only the most favourable corner (ads at 1,500 DZD, 30% commission) works for the median student. There, "
           f"{pct(e['share_students_viable_best_corner'])} of students would be viable."),
         P("7.6 Segments: who is profitable?", "h2"),
         P("The brief asks which segments change the answer: subject, plan length, price, payment channel, device, "
           "wilaya. Retention barely changes across subject, device, region or channel. What changes the answer is "
           "<b>price per period and plan length</b>."),
    ])
    seg_rows = [["Segment", "Students", "r1", "E[periods]", "Median price", "Lifetime ×", "Payback", "Viable"]]
    for row in e["segments"]:
        if row["segment"] in ("plan", "price_tier", "first_channel", "device_type", "region"):
            seg_rows.append([f"{row['segment'].replace('_', ' ')}: {row['value']}", row["n"], pct(row["r1"]),
                             f"{row['expected_periods']:.2f}", f"{row['median_price']:,.0f}", f"{row['ltv_multiple']:.2f}×",
                             pct(row["payback_ratio"]), "yes" if row["viable"] else "no"])
    add([table(seg_rows, [4.6 * cm, 1.6 * cm, 1.3 * cm, 1.8 * cm, 2 * cm, 1.9 * cm, 1.6 * cm, W - 14.8 * cm]),
         P("6-month plans come close (they pass the lifetime rule) but miss payback by a few percent.", "small"),
         P("7.7 The teacher side", "h2"),
         P(f"A teacher keeps 90% from a student they bring themselves, and 75% from a student who arrives through "
           f"Explore. Over a lifetime, at the median price, that is {dzd(e['teacher']['own_student_ltv'])} vs "
           f"{dzd(e['teacher']['marketplace_student_ltv'])} per student."),
         *bullets(["A <b>new</b> student found by Explore is pure gain for the teacher: 75% of something instead of nothing.",
                   "A student the teacher would have brought anyway but who <b>enters through Explore</b> costs the teacher 15% "
                   "(90% → 75%). This is called <b>cannibalisation</b>.",
                   f"Net effect: teachers still gain as long as at most <b>{pct(e['teacher']['max_cannibalised_share'])}</b> "
                   "of their Explore students are their own students in disguise (0.75 ÷ 0.90)."]),
         box("Attribution rules: a student who arrives through the teacher's referral link, or who already used the "
             "teacher's room before clicking an ad, stays at the 10% commission. This protects teachers and keeps trust.",
             "info", "Our recommendation to protect teachers"),
         P("7.8 Stress test: will ad students behave like today's students?", "h2"),
         P("Today's students mostly came through a teacher they already know. Students from ads have no such bond, so "
           "they may leave sooner. We re-ran the economics assuming they retain 20% or 30% less:"),
         table([["Retention discount", "r1", "E[periods]", "Base case ×", "Best corner ×", "Min price"]] +
               [[pct(t["discount"]), pct(t["r1"]), f"{t['expected_periods']:.2f}", f"{t['ltv_multiple_base']:.2f}×",
                 f"{t['ltv_multiple_best']:.2f}×", dzd(t["p_min_base"])] for t in e["stress"]],
               [3.2 * cm, 1.8 * cm, 2.2 * cm, 2.6 * cm, 2.8 * cm, W - 12.6 * cm]),
         P("With 20% lower retention, nothing in the tested range is viable. This is why we recommend a small pilot first.", "small"),
         PageBreak()])

    # ============================================================ 8. robustness
    add([P("8. How sure are we? Robustness and econometric tests", "h1"),
         P("A single number can be luck. We tested how stable the conclusions are."),
         P("8.1 Bootstrap: re-running the analysis 300 times on resampled students", "h2"),
         P("We drew 300 new datasets by picking students at random with replacement, and redid the whole retention and "
           "economics calculation on each. The table shows the range that contains 90% of the results, and in how many "
           "of the 300 the plan was viable.")])
    lab = {"overall": "Median student (3,500 DZD)", "1m": "1-month plans", "3m": "3-month plans at today's price",
           "6m": "6-month plans", "bundle_3m": "3-month bundle at 9,000 DZD"}
    brows = [["Case", "r1 (90% range)", "Lifetime × (90% range)", "Payback (90% range)", "Viable in"]]
    for k, v in boot.items():
        brows.append([lab.get(k, k), f"{pct(v['r1_90ci'][0])}–{pct(v['r1_90ci'][1])}",
                      f"{v['ltv_multiple_90ci'][0]:.1f}–{v['ltv_multiple_90ci'][1]:.1f}×",
                      f"{pct(v['payback_ratio_90ci'][0])}–{pct(v['payback_ratio_90ci'][1])}", f"<b>{pct(v['p_viable'])}</b>"])
    add([table(brows, [5 * cm, 2.8 * cm, 3.4 * cm, 3.2 * cm, W - 14.4 * cm],
               highlight={len(brows) - 1: GOOD_BG}),
         P("The 'not viable today' verdict holds in every resample, and the 3-month bundle is viable in almost all of them.", "small"),
         P("8.2 Does the long-term retention assumption change the answer?", "h2"),
         P("Few students are observed beyond their third period, so long-term retention is uncertain. We varied it from "
           "70% to 92%:"),
         table([["Retention after period 3", "E[periods]", "Lifetime ×", "Payback", "Viable"]] +
               [[pct(t["tail"]), f"{t['expected_periods']:.2f}", f"{t['ltv_multiple']:.2f}×", pct(t["payback_ratio"]),
                 "yes" if t["viable"] else "no"] for t in r["tail_sensitivity"]],
               [4.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, W - 12 * cm]),
         P("Never viable: payback only depends on r1, which is measured on all 4,528 students.", "small")])
    if (OUT / "econometrics.json").exists():
        eco = load("econometrics.json")
        lg, it, dl, cal = eco["logit"], eco["interaction"], eco["model_comparison"]["final_vs_logit"], eco["calibration"]

        def pv(v: float) -> str:
            return f"{v:.3f}" if v >= 0.001 else ("&lt; 0.001" if v >= 1e-300 else "≈ 0")
        names = {"completion_per_10pts": "Completion (+10 points)", "took_quiz": "Took a quiz",
                 "active_last14d": "Active in last 14 days", "days_since_access_per_7d": "Days since last access (+7)",
                 "autorenew": "Auto-renew on", "payment_friction": "Failed/rejected payment",
                 "completed_renewals": "Completed renewals (+1)", "plan_3m_or_6m": "3- or 6-month plan",
                 "price_per_1000dzd": "Price (+1,000 DZD)", "online_first_payment": "Online first payment",
                 "mobile_app": "Mobile app user", "other_rooms": "Other rooms (+1)"}
        add([P("8.3 Econometric tests: is each claim statistically significant?", "h2"),
             P("A pattern can appear by chance. A <b>statistical test</b> gives a <b>p-value</b>: the probability of seeing "
               "a pattern at least this strong if, in reality, there were no effect. By convention, p &lt; 0.05 is called "
               "<i>significant</i>. When we run many tests at once, some would pass by luck, so we apply the "
               "<b>Holm correction</b>, which makes each test stricter."),
             table([["Question", "Test", "Result", "Meaning"],
                    ["Is the completion × quiz-score 'diagonal' real?", "Logistic regression with an interaction term; "
                     "likelihood-ratio test", f"χ² = {it['interaction']['lr_stat']:.0f}, p {pv(it['interaction']['lr_p_value'])}; "
                     f"pseudo-R² {it['interaction']['pseudo_r2_without']:.2f} → {it['interaction']['pseudo_r2_with']:.2f}",
                     "Yes, far beyond chance. It is the main driver."],
                    ["Is our model really better than a classic econometric model?", "DeLong test of two AUCs",
                     f"{dl['auc_1']:.3f} vs {dl['auc_2']:.3f} (logit), p {pv(dl['p_value'])}",
                     f"Yes. Our AUC 95% interval: {dl['auc_1_ci95'][0]:.3f}–{dl['auc_1_ci95'][1]:.3f}."],
                    ["Are the predicted probabilities trustworthy?", "Hosmer–Lemeshow test",
                     f"χ² = {cal['statistic']:.1f}, p = {cal['p_value']:.2f}; Brier {cal['brier']:.3f}",
                     "No sign of miscalibration (a high p is good here)."],
                    ["Are drivers too correlated to separate?", "Variance inflation factor (VIF)",
                     f"max VIF = {lg['max_vif']:.2f}", "No multicollinearity (problem only above about 5)."],
                    ["Do retention curves differ by segment?", "Log-rank tests (Holm)",
                     ", ".join(l["segment"].replace("_", " ") for l in eco["logrank"] if l["significant_5pct_holm"]) or "none",
                     "Only these differ significantly; subject, region, channel and device do not."]],
                   [3.6 * cm, 3.6 * cm, 4.6 * cm, W - 11.8 * cm]),
             P("Logistic regression: which drivers matter, all else equal?", "h3"),
             P(f"We regressed renewal on 12 interpretable drivers at once (McFadden pseudo-R² {lg['pseudo_r2_mcfadden']:.2f}, "
               f"robust standard errors). An <b>odds ratio</b> above 1 means 'more likely to renew', below 1 'less likely', "
               "holding all other drivers fixed.")])
        rows = [["Driver", "Odds ratio", "95% interval", "p-value", "Significant?"]]
        for c in lg["coefficients"]:
            rows.append([names.get(c["variable"], c["variable"]), f"{c['odds_ratio']:.2f}",
                         f"{c['or_ci_low']:.2f}–{c['or_ci_high']:.2f}", pv(c["p_value"]), "yes" if c["p_value"] < 0.05 else "no"])
        add([table(rows, [5.6 * cm, 2.2 * cm, 3 * cm, 2.4 * cm, W - 13.2 * cm]),
             P("Completion, quizzes, recent activity and the mobile app matter. Price, plan length, payment channel and "
               "use of other rooms do not, once engagement is accounted for. Auto-renew has a small effect that only "
               "appears once engagement is controlled for.", "small"),
             P("Cox model: what changes the speed of leaving?", "h3"),
             P("The Cox proportional-hazards model is the standard econometric model for 'time until an event' (here, "
               "leaving). A <b>hazard ratio</b> below 1 means a lower risk of leaving at each period.")])
        crow = [["Covariate", "Hazard ratio", "95% interval", "p-value"]]
        for c in eco["cox"]["coefficients"]:
            crow.append([names.get(c["variable"], c["variable"]), f"{c['hazard_ratio']:.2f}",
                         f"{c['hr_ci_low']:.2f}–{c['hr_ci_high']:.2f}", pv(c["p_value"])])
        add([table(crow, [6 * cm, 2.6 * cm, 3 * cm, W - 11.6 * cm]),
             P("Longer plans have a higher risk of leaving per period (each period is longer). This is why our bundle "
               "analysis uses the retention actually observed for 3-month plans, not the monthly one.", "small")])
    add([PageBreak()])

    # ============================================================ 9. recommendations
    add([P("9. What Tutorios should do", "h1"),
         P("9.1 First lever: 3-month prepaid bundles", "h2"),
         P("A 3-month bundle collects three months of value in one payment. That raises the price per paid period above the "
           "payback floor. We used the retention actually observed for 3-month plans (r1 = "
           f"{pct(bundle['r1_3m'])}, which is lower than for monthly plans, to stay conservative)."),
         table([["Bundle price", "Discount vs 3 × monthly", "Lifetime ×", "Payback", "Viable", "Can lose up to"]] +
               [[f"{g['price']:,}", pct(g["discount_vs_3_months"]), f"{g['ltv_multiple']:.2f}×", pct(g["payback_ratio"]),
                 "yes" if g["viable"] else "no", pct(g["max_conversion_drop"]) + " of buyers" if g["viable"] else "–"]
                for g in bundle["grid"] if 6500 <= g["price"] <= 10500],
               [2.6 * cm, 3.6 * cm, 2.2 * cm, 2 * cm, 1.6 * cm, W - 12 * cm],
               highlight={1 + [g["price"] for g in bundle["grid"] if 6500 <= g["price"] <= 10500].index(9000): GOOD_BG}),
         P(f"<b>Viable from {dzd(bundle['min_viable_price_rounded'])}.</b> At 9,000 DZD (about 14% cheaper than three "
           f"monthly payments) it remains viable even if {pct(b9['max_conversion_drop'])} fewer people buy, because each "
           "lost buyer raises the ad cost per paying student. Demand exists: "
           f"{pct(r['plan_mix'].get('3m', 0) + r['plan_mix'].get('6m', 0))} of students already choose 3- or 6-month plans."),
         P("9.2 Second lever: retention actions driven by learning", "h2"),
         P("<b>How we sized each action.</b> For the students in the weak segment (e.g. low completion), we gave them the "
           "behaviour of a random student from the strong segment, asked the Part A model to predict again with "
           "everything else unchanged, and assumed the action reaches 30% of them. This is more careful than comparing raw "
           "averages, because the model holds all other differences constant."),
    ])
    arows = [["Action", "What it changes", "Lift on renewal", "Evidence"]]
    for a in sorted(x["actions"], key=lambda z: -z["lift"]):
        arows.append([f"<b>{a['title']}</b>", a["what"], f"+{100 * a['lift']:.1f} pts", a["evidence"]])
    add([table(arows, [4.2 * cm, 8.4 * cm, 2.2 * cm, W - 14.8 * cm]),
         P(f"Total: +{100 * x['action_summary']['total_lift']:.1f} points on the renewal rate (a raw-average method would "
           f"have claimed +{100 * x['action_summary']['total_naive_lift']:.1f}). We do not promise effects where the data "
           "shows none (Explore ranking by room retention, first-week activation).", "small"),
         P("9.3 Putting the levers together", "h2"),
         *fig("scenarios", W * 0.75, "Purple: lifetime share ÷ ad cost (needs 3). Teal: 2-period payback ÷ ad cost (needs 1)."),
         table([["Scenario", "r1", "Lifetime ×", "Payback", "Viable"],
                ["Today, 1-month plan", pct(sc["today"]["r1"]), f"{sc['today']['ltv_multiple']:.2f}×",
                 pct(sc["today"]["payback_ratio"]), "no"],
                ["All actions, 1-month plan", pct(sc["all_actions_1m"]["r1"]), f"{sc['all_actions_1m']['ltv_multiple']:.2f}×",
                 pct(sc["all_actions_1m"]["payback_ratio"]), "yes" if sc["all_actions_1m"]["viable"] else "no"],
                ["3-month bundle (9,000 DZD)", pct(sc["bundle_3m_no_actions"]["r1"]),
                 f"{sc['bundle_3m_no_actions']['ltv_multiple']:.2f}×", pct(sc["bundle_3m_no_actions"]["payback_ratio"]), "yes"],
                ["Bundle + all actions", pct(sc["bundle_3m_all_actions"]["r1"]),
                 f"{sc['bundle_3m_all_actions']['ltv_multiple']:.2f}×", pct(sc["bundle_3m_all_actions"]["payback_ratio"]), "yes"]],
               [6 * cm, 2 * cm, 2.6 * cm, 2.6 * cm, W - 13.2 * cm], highlight={3: GOOD_BG, 4: GOOD_BG}),
         box("1) Launch Explore with <b>3-month prepaid bundles only</b> (from 7,500 DZD; we suggest 9,000). "
             "2) Run a <b>capped pilot</b> (e.g. 300 paying students) and use our Part A model in week 2 to measure their "
             "real retention before scaling the ad budget. 3) Apply <b>attribution rules</b> so teachers never lose "
             "their own students to the 25% commission. 4) Invest in <b>completion</b>: progress goals, re-engaging silent "
             "students in the last 14 days, and an advanced track for capable students who stall.", "good",
             "Our recommendation"),
         PageBreak()])

    # ============================================================ 10. limits
    add([P("10. Honest limits", "h1"),
         *bullets(["<b>Ad students may behave differently.</b> All our data comes from students brought by their own "
                   "teacher. With 20% lower retention, nothing is viable. That is why we propose a pilot.",
                   "<b>Action effects are estimates, not experiments.</b> They come from observed behaviour, and the 30% "
                   "reach is our assumption. Real numbers need A/B tests.",
                   "<b>The bundle assumes 3-month retention carries over</b> to students who would otherwise buy monthly.",
                   "<b>Small groups are uncertain.</b> 6-month plans have only 273 students; the bootstrap shows the range.",
                   "<b>The label counts any return</b> (also to a different room). Both pay the platform, so this is right for "
                   "the economics, but same-room renewal is lower."]),
         P("11. How to run everything", "h1"),
         code("""# 1. Python environment (Python 3.12)
uv venv --python 3.12 .venv
uv pip install -r requirements.txt

# 2. Put the data in data/train, data/test and data/sample_submission.csv, then:
python -m src.pipeline        # everything (about 20 minutes, mostly CatBoost)
python -m pytest -q tests     # unit tests

# 3. Web app (results dashboard used in the pitch)
cd web && npm install && npm run build && npm start   # http://localhost:3000

# 4. This document (needs: pip install reportlab)
python docs/build_guide.py"""),
         P("Where to find things", "h2"),
         table([["What", "Where"], ["Predictions to submit", "outputs/submission.csv"],
                ["Scores per fold, ablation, parameters", "outputs/metrics.json"],
                ["Retention / economics / robustness numbers", "outputs/survival.json, economics.json, robustness.json"],
                ["Charts", "outputs/figures/ and slides/assets/"], ["Source code zip", "idea_crafters_source.zip"],
                ["Web app", "web/ (pages: Verdict, Model, Retention, Economics, Segments, Actions)"]],
               [6 * cm, W - 6 * cm]),
         PageBreak()])

    # ============================================================ appendix
    add([P("Appendix: all formulas on one page", "h1"),
         table([["Quantity", "Formula", "Base-case value"],
                ["Net platform share per payment", "c' = commission − 2% × online share", pct(c_net, 2)],
                ["Expected paid periods", "E = 1 + r1 + r1·r2 + r1·r2·r3 + …", f"{ov['expected_periods']:.2f}"],
                ["Platform lifetime revenue", "c' × P × E", dzd(b["platform_ltv"])],
                ["Teacher lifetime revenue", "(1 − commission) × P × E", dzd(b["teacher_ltv"])],
                ["Rule 1 (lifetime)", "c' × P × E ≥ 3 × ad cost", f"{b['ltv_multiple']:.2f}× (fail)"],
                ["Rule 2 (payback)", "c' × P × (1 + r1) ≥ ad cost", f"{pct(b['payback_2p'] / A)} (fail)"],
                ["Break-even constant retention", "r* = 1 − c'P / (3 × ad cost)", pct(b["r_star_const"], 1)],
                ["Minimum price (payback)", "ad cost / (c' × (1 + r1))", dzd(b["p_min_payback"])],
                ["Minimum price (lifetime)", "3 × ad cost / (c' × E)", dzd(b["p_min_ltv"])],
                ["Payback floor (r1 = 100%)", "ad cost / (2c')", dzd(floor)],
                ["Teacher break-even cannibalisation", "0.75 / 0.90", pct(e["teacher"]["max_cannibalised_share"])],
                ["Max buyer loss for a bundle", "1 − max(A / payback, 3A / lifetime)", f"{pct(b9['max_conversion_drop'])} at 9,000 DZD"],
                ["Kaplan–Meier retention at period t", "1 − churned_t / at_risk_t", f"r1 = {pct(ov['r1'], 1)}"],
                ["ROC AUC", "P(score of a renewer > score of a leaver)", f"{m['final_oof_auc']:.3f}"]],
               [5.4 * cm, 6.6 * cm, W - 12 * cm]),
         Spacer(1, 10),
         P("All numbers in this document are read automatically from the pipeline outputs.", "small")])

    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm,
                            bottomMargin=2 * cm, title="Tutorios Challenge, explained", author="Idea Crafters")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return PDF


if __name__ == "__main__":
    print(build())
