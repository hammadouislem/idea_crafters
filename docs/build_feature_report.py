"""Build docs/Feature_Engineering_Summary.pdf: how feature engineering improved the Part A renewal model.

Numbers are read from outputs/*.json where they exist; sweep and ablation values come from the README
(they were produced by src/tune.py and the feature-selection sweep and are not all stored in JSON).
Run: .venv/Scripts/python.exe docs/build_feature_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"
PDF = ROOT / "docs" / "Feature_Engineering_Summary.pdf"

FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("UI", str(FONTS / "segoeui.ttf")))
pdfmetrics.registerFont(TTFont("UI-B", str(FONTS / "segoeuib.ttf")))
pdfmetrics.registerFont(TTFont("UI-I", str(FONTS / "segoeuii.ttf")))
pdfmetrics.registerFont(TTFont("Mono", str(FONTS / "consola.ttf")))
pdfmetrics.registerFontFamily("UI", normal="UI", bold="UI-B", italic="UI-I", boldItalic="UI-B")

INK, MUTED, ACCENT, GOOD, BAD, RULE = (colors.HexColor(c) for c in
                                       ("#14161f", "#5b6170", "#5b5bd6", "#0f9f7a", "#e5484d", "#e3e5ec"))

H1 = ParagraphStyle("h1", fontName="UI-B", fontSize=22, leading=27, textColor=INK, spaceAfter=4)
SUB = ParagraphStyle("sub", fontName="UI", fontSize=10.5, leading=14, textColor=MUTED, spaceAfter=14)
H2 = ParagraphStyle("h2", fontName="UI-B", fontSize=14, leading=18, textColor=ACCENT, spaceBefore=12, spaceAfter=6)
BODY = ParagraphStyle("body", fontName="UI", fontSize=10, leading=14.5, textColor=INK, spaceAfter=6)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=14, bulletIndent=2, spaceAfter=3)
CAP = ParagraphStyle("cap", fontName="UI-I", fontSize=8.5, leading=11, textColor=MUTED, spaceAfter=10)
CODE = ParagraphStyle("code", fontName="Mono", fontSize=8.3, leading=11, textColor=INK,
                      backColor=colors.HexColor("#f4f5f8"), borderPadding=6, spaceAfter=10)


def bullets(items: list[str]) -> list[Paragraph]:
    return [Paragraph(t, BUL, bulletText="•") for t in items]


def table(rows: list[list[str]], widths: list[float], highlight: set[int] = frozenset()) -> Table:
    cell = ParagraphStyle("cell", parent=BODY, fontSize=9.2, leading=12, spaceAfter=0)
    head = ParagraphStyle("head", parent=cell, fontName="UI-B", textColor=colors.white)
    data = [[Paragraph(c, head if i == 0 else cell) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, hAlign="LEFT")
    style = [("BACKGROUND", (0, 0), (-1, 0), ACCENT), ("LINEBELOW", (0, 1), (-1, -1), 0.5, RULE),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 4),
             ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    style += [("BACKGROUND", (0, r), (-1, r), colors.HexColor("#dcdcfb")) for r in highlight]
    t.setStyle(TableStyle(style))
    return t


def figure(name: str, width: float, caption: str) -> KeepTogether:
    path = FIG / f"{name}.png"
    if not path.exists():
        raise FileNotFoundError(path)
    img = Image(str(path))
    img.drawHeight = width * img.imageHeight / img.imageWidth
    img.drawWidth = width
    return KeepTogether([img, Paragraph(caption, CAP)])


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("UI", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.2 * cm, "Idea Crafters · Tutorios Challenge · Feature engineering summary")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
    canvas.restoreState()


def main() -> None:
    metrics = json.loads((OUT / "metrics.json").read_text(encoding="utf-8"))
    explain = json.loads((OUT / "explain.json").read_text(encoding="utf-8"))
    fs = metrics["feature_selection"]
    compact = fs["selected_features"][: fs["compact_top_k"]]
    n_cs_compact = sum(f.startswith("cs_") for f in compact)
    shap = explain["shap_top"][:10]
    W = A4[0] - 4 * cm

    s: list = [
        Paragraph("How we improved the feature engineering", H1),
        Paragraph(f"Part A renewal model · {metrics['n_train']:,} train students · positive rate "
                  f"{metrics['positive_rate']:.0%} · {metrics['cv']}", SUB),
        Paragraph("Summary", H2),
        *bullets([
            "<b>One new feature family did most of the work.</b> The completion-vs-quiz-score mismatch "
            "features (<font name='Mono'>cs_*</font>) added <b>+0.006 AUC</b>, consistent in all 3 CV repeats.",
            f"<b>In-fold feature selection</b> cut {fs['n_features_available']} features to "
            f"<b>{fs['final_top_k']}</b> at the same score. A {fs['compact_top_k']}-feature compact model keeps "
            f"99.8% of the AUC, and <b>{n_cs_compact} of its {fs['compact_top_k']}</b> features are engineered "
            "<font name='Mono'>cs_*</font> features.",
            "<b>A spline model (GAM)</b> on the same mismatch features adds about +0.0015 in the blend.",
            "<b>Leakage safeguards</b> are built into every feature, so the score can be trusted.",
            f"Final out-of-fold AUC: <b>{metrics['final_oof_auc']:.3f}</b> (baseline 0.844).",
        ]),

        Paragraph("1 · Completion-vs-quiz-score mismatch features", H2),
        Paragraph("<b>Insight from EDA.</b> Students renew when course completion and quiz score are at the "
                  "<i>same level</i> (both low or both high). When they diverge, renewal is close to 0: high "
                  "scorers who keep progressing renew 96%, high scorers who stall renew 1%.", BODY),
        Paragraph("<b>Why trees needed help.</b> This is a diagonal pattern in the (completion, score) plane. "
                  "Tree splits cut one feature at a time, so they can only approximate a diagonal with a "
                  "staircase of many splits. Giving the model the gap directly lets it split once.", BODY),
        figure("quiz_paradox", W * 0.78, "Renewal by completion and quiz score: the 'quiz paradox' that "
               "motivated the mismatch features."),
        KeepTogether([
        Paragraph("<b>What we added</b> (<font name='Mono'>src/features.py</font>, learning_features):", BODY),
            Preformatted(
                "comp = own_completion / 100\n"
                "for src in [quiz_score_mean, quiz_score_last, quiz_score_own, quiz_score_first]:\n"
                "    cs_gap_<src>    = |comp - src|      # size of the mismatch\n"
                "    cs_signed_<src> = comp - src        # direction: ahead of or behind level\n"
                "cs_product = comp * quiz_score_mean     # both high together", CODE)
        ]),
        Paragraph("New supporting score features: <font name='Mono'>quiz_score_own</font>, "
                  "<font name='Mono'>quiz_score_first</font> (first attempt only) and "
                  "<font name='Mono'>quiz_score_max</font>.", BODY),
        Paragraph("<b>Result: +0.006 AUC</b>, the same direction in all 3 repeats of the 5×3 CV. Fold-to-fold "
                  "std is about 0.015, so we only trusted gains that were consistent across repeats.", BODY),

        Paragraph("2 · The engineered features are now the model's top drivers", H2),
        table([["Rank", "Feature", "Mean |SHAP|"]] +
              [[str(i + 1), (f"<b><font name='Mono' color='#5b5bd6'>{r['feature']}</font></b>  (new)" if r['feature'].startswith('cs_') else f"<font name='Mono'>{r['feature']}</font>"), f"{r['mean_abs_shap']:.3f}"]
               for i, r in enumerate(shap)],
              [1.6 * cm, 8 * cm, 3 * cm],
              highlight={i + 1 for i, r in enumerate(shap) if r["feature"].startswith("cs_")}),
        Paragraph("Highlighted rows are engineered mismatch features: the two strongest features in the model "
                  "are both new.", CAP),

        Paragraph("3 · In-fold feature selection (fewer variables, same score)", H2),
        Paragraph("Inside each training fold, features are ranked by LightGBM gain (averaged over 3 seeds) "
                  "using that fold's rows only, and the top k are kept. Ranking on the full training set before "
                  "CV would leak validation information into the selection.", BODY),
        table([["Features kept", "CV AUC (5×2)", "Note"],
               ["all 125", "0.8546", ""],
               ["<b>top 80</b>", "<b>0.8548</b>", "final model: same score, 36% fewer variables"],
               ["50", "0.8542", ""],
               ["35", "0.8536", ""],
               ["15", "0.8527", f"compact model: 99.8% of the AUC, {n_cs_compact}/15 are cs_*"]],
              [3.4 * cm, 3.2 * cm, 8.4 * cm], highlight={2}),
        Spacer(1, 8),

        Paragraph("4 · Spline logistic model (GAM) on the mismatch features", H2),
        Paragraph("<font name='Mono'>src/gam.py</font> fits additive cubic splines on the "
                  "<font name='Mono'>cs_*</font> features, so the diagonal is modelled as a smooth curve where trees "
                  "use steps. Alone it scores 0.852. Rank-blended with the trees it adds about +0.0015 (OOF blend "
                  f"weight {metrics['blend_weights']['gam']}, plateau 0.2–0.5). Imputation, knots, scaling and "
                  "coefficients are all fitted inside each fold.", BODY),

        Paragraph("5 · Leakage safeguards built into the features", H2),
        *bullets([
            "<b>Time cut-off:</b> every behavioural table is cut at the student's <font name='Mono'>expires_at</font>; "
            "an assert guards it (0 violations, <font name='Mono'>outputs/leakage_report.json</font>).",
            "<b>Relative time only:</b> days before expiry (last 7/14/30) or days after start (first 14). The only "
            "calendar feature is expiry month/week, known at prediction time.",
            "<b>Target encoding in-fold:</b> <font name='Mono'>room_id</font>, <font name='Mono'>teacher_id</font>, "
            "<font name='Mono'>wilaya_id</font> use a nested 5-fold OOF encoding inside each training fold.",
            "<b>Missing-value flags:</b> e.g. no own-room progress row (8% of students), "
            "<font name='Mono'>last_accessed_at</font>, <font name='Mono'>avg_rating</font>.",
            "<b>De-duplication:</b> <font name='Mono'>analytics_events</font> duplicates dropped "
            "(1,122 train rows, 274 test rows).",
        ]),

        Paragraph("6 · Ablation: where the signal lives", H2),
        table([["Model (LightGBM, 5×3 CV)", "AUC"],
               ["all features", "0.855"],
               ["<b>without learning family (incl. cs_*)</b>", "<b>0.664</b>"],
               ["without engagement", "0.853"],
               ["without payments / context / renewal intent / cross-room / target encoding", "0.854–0.855"]],
              [12 * cm, 3 * cm], highlight={2}),
        Spacer(1, 6),
        figure("ablation", W * 0.8, "Removing the learning features costs 0.19 AUC; any other family costs at most 0.002."),

        Paragraph("Context: the full path from 0.844 to 0.858", H2),
        table([["Step", "Gain", "Type"],
               ["Mismatch features (cs_*)", "+0.006", "feature engineering"],
               ["Shallower trees (4 leaves)", "+0.005", "tuning"],
               ["In-fold selection 125 → 80", "±0.000", "feature engineering (simplicity)"],
               ["Spline GAM in the blend", "+0.0015", "model, built on cs_* features"],
               ["CatBoost blend", "+0.001", "model"]],
              [7 * cm, 2.5 * cm, 5.5 * cm], highlight={1, 3}),
        Spacer(1, 6),
        Paragraph("Caveat: the README mentions 128 feature columns in one place; the selection pipeline reports "
                  f"{fs['n_features_available']} available features, which is the number used here.", CAP),
    ]

    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=2 * cm, title="Feature Engineering Summary",
                            author="Idea Crafters")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print(PDF)


if __name__ == "__main__":
    main()
