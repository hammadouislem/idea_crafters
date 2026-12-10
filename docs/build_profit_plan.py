"""Build docs/Platform_Profit_Plan.pdf: how Tutorios can earn more per student (Part B recommendations).

Scenario and action numbers are read from outputs/explain.json; pricing and robustness figures come from the
README (src/robustness.py, src/economics.py). Run: .venv/Scripts/python.exe docs/build_profit_plan.py
"""
from __future__ import annotations

import json

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer

from build_feature_report import BODY, CAP, H1, H2, MUTED, OUT, ROOT, SUB, bullets, figure, table

PDF = ROOT / "docs" / "Platform_Profit_Plan.pdf"
AD_COST = 2500  # base-case ad cost per paying student (DZD)
EVIDENCE = {"strong": "strong", "weak": "weak", "none": "none"}


def footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("UI", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(2 * cm, 1.2 * cm, "Idea Crafters · Tutorios Challenge · Platform profit plan")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
    canvas.restoreState()


def pct(x: float) -> str:
    """Whole percent. explain.json stores ratios rounded to 3 dp (0.555 for 0.5548), so nudge down before rounding."""
    return f"{round(x * 100 - 0.01):d}%"


def dzd(x: float) -> str:
    return f"{x:,.0f} DZD"


def main() -> None:
    ex = json.loads((OUT / "explain.json").read_text(encoding="utf-8"))
    sc = ex["action_summary"]["scenarios"]
    today, acts, bundle, both = sc["today"], sc["all_actions_1m"], sc["bundle_3m_no_actions"], sc["bundle_3m_all_actions"]
    life = {k: v["ltv_multiple"] * AD_COST for k, v in sc.items()}  # platform lifetime revenue per student
    W = A4[0] - 4 * cm

    actions = sorted(ex["actions"], key=lambda a: -a["lift"])
    do = [a for a in actions if a["lift"] > 0]
    skip = [a for a in actions if a["lift"] <= 0]

    def row(name, s, key, price):
        return [name, price, f"{s['r1']:.1%}", f"{s['expected_periods']:.2f}", dzd(life[key]),
                f"{s['ltv_multiple']:.2f}×", pct(s['payback_ratio']),
                "<b><font color='#0f9f7a'>yes</font></b>" if s["viable"] else "<font color='#e5484d'>no</font>"]

    s: list = [
        Paragraph("How the platform can earn more", H1),
        Paragraph("Tutorios Explore + paid ads · Part B recommendations · base case: ad cost 2,500 DZD per "
                  "paying student, 25% commission", SUB),

        Paragraph("The answer in one paragraph", H2),
        Paragraph(f"Today each ad-acquired student brings the platform about <b>{dzd(life['today'])}</b> over their "
                  f"whole lifetime, only <b>{today['ltv_multiple']:.2f}×</b> the ad cost (the bar is 3×), and only "
                  f"<b>{pct(today['payback_ratio'])}</b> of the ad cost comes back within 2 periods. "
                  "<b>Retention work alone cannot fix this</b>: at 3,500 DZD a month even 100% retention misses "
                  "payback, because payback needs a price of at least 5,027 DZD per period. "
                  f"<b>Price structure is the main lever.</b> A 3-month prepaid bundle at 9,000 DZD raises lifetime "
                  f"revenue per student to <b>{dzd(life['bundle_3m_no_actions'])}</b> "
                  f"({life['bundle_3m_no_actions'] / life['today']:.1f}× today). Adding the retention actions on top "
                  f"takes it to <b>{dzd(life['bundle_3m_all_actions'])}</b> "
                  f"({life['bundle_3m_all_actions'] / life['today']:.1f}× today).", BODY),

        Paragraph("Scenarios: platform revenue per ad-acquired student", H2),
        table([["Scenario", "Price", "r1", "Paid periods", "Platform lifetime", "÷ ad cost", "2-period payback", "Viable"],
               row("Today (1-month)", today, "today", "3,500 / mo"),
               row("+ retention actions", acts, "all_actions_1m", "3,500 / mo"),
               row("<b>3-month bundle</b>", bundle, "bundle_3m_no_actions", "9,000 / 3 mo"),
               row("<b>Bundle + actions</b>", both, "bundle_3m_all_actions", "9,000 / 3 mo")],
              [3.1 * cm, 2.4 * cm, 1.3 * cm, 1.6 * cm, 2.5 * cm, 1.5 * cm, 1.8 * cm, 1.4 * cm], highlight={3, 4}),
        Paragraph("Viable = lifetime platform share ≥ 3× ad cost AND ad cost earned back within the first 2 paid "
                  "periods. Bundle periods are 3 months, so its r1 and period counts are not comparable to the "
                  "monthly rows; the revenue columns are.", CAP),
        figure("scenarios", W * 0.75, "Lifetime share and 2-period payback relative to ad cost, by scenario "
               "(dashed lines are the 3× and 1× bars)."),

        Paragraph("Lever 1 · Sell 3-month prepaid bundles (biggest impact)", H2),
        *bullets([
            "<b>Price:</b> 9,000 DZD for 3 months (14% below 3 × 3,500). The cheapest viable price is 7,500 DZD, "
            "a 29% discount, which leaves room for promotions.",
            "<b>Why it works:</b> the platform collects 3 months up front, so the ad cost is recovered in the first "
            f"payment ({pct(bundle['payback_ratio'])} payback in 2 periods vs {pct(today['payback_ratio'])} today).",
            "<b>Robust:</b> viable in 99% of 300 bootstrap resamples (lifetime 3.2–4.4×). It stays viable even if "
            "20% fewer students buy at that price.",
            "<b>Demand exists:</b> 15% of students already choose 3- or 6-month plans without being pushed.",
            "<b>Rule:</b> students who come through Explore ads are offered bundles only, not the 1-month plan.",
        ]),
        Paragraph("6-month plans reach 3.1× lifetime but only 98% payback, so they are just short; they can stay "
                  "on offer for students who are not ad-acquired.", BODY),

        Paragraph("Lever 2 · Keep students longer (retention actions)", H2),
        Paragraph("Each action targets a driver the Part A model found. The lift is a model what-if: weak students "
                  "get the driver values of a strong student, the model re-predicts with everything else fixed, and "
                  "we assume 30% of weak students are reached.", BODY),
        table([["Action", "What to build", "r1 lift", "Evidence"]] +
              [[f"<b>{a['title']}</b>", a["what"], f"+{a['lift'] * 100:.1f} pts", EVIDENCE[a["evidence"]]]
               for a in do],
              [3.6 * cm, 8.6 * cm, 1.8 * cm, 2.0 * cm], highlight={1}),
        Spacer(1, 6),
        Paragraph(f"Together: r1 {today['r1']:.1%} → {acts['r1']:.1%}, paid periods {today['expected_periods']:.2f} → "
                  f"{acts['expected_periods']:.2f}, platform lifetime {dzd(life['today'])} → "
                  f"{dzd(life['all_actions_1m'])} per student (+{life['all_actions_1m'] / life['today'] - 1:.0%}). "
                  "Worth doing, but on the 1-month plan it still does not reach 3×.", BODY),
        Paragraph("<b>Not recommended (no measurable effect out of sample):</b> " +
                  "; ".join(a["title"] for a in skip) + ".", BODY),
        figure("driver_gaps", W * 0.75, "Renewal gap between strong and weak students for each driver."),

        Paragraph("Lever 3 · Control acquisition cost and commission", H2),
        *bullets([
            "<b>Best corner</b> (ad cost 1,500 DZD, 30% commission): viable for the median student (3.1×) and for "
            "70% of students, even on monthly plans.",
            "<b>Risk:</b> our data is teacher-brought students. If ad students retain 20% less, the base case falls "
            "to 0.8× and even the best corner falls to 1.6×.",
            "<b>So:</b> cap ads at a <b>300-student pilot</b>, score those students with the Part A model in week 2, "
            "and measure their real r1 before scaling the ad budget.",
        ]),

        Paragraph("Lever 4 · Keep teachers on side", H2),
        Paragraph("Teachers bring most students today, so profit must not come from taking their students. "
                  "Students who arrive through a teacher's referral link or were already in that teacher's room stay "
                  "at the 10% commission. Teachers still gain overall as long as at most 83% of their Explore students "
                  "are students they would have brought anyway.", BODY),

        KeepTogether([
            Paragraph("Roadmap and KPIs", H2),
            table([["Phase", "Do", "Measure (go / no-go)"],
                   ["1 · Month 1", "Launch 3-month bundle at 9,000 DZD for Explore; attribution rules for teachers",
                    "Bundle take-up ≥ 80% of the 1-month baseline (viable down to a 20% drop)"],
                   ["2 · Months 1–3", "300-student ad pilot; Part A score at week 2",
                    "Real r1 of ad students; lifetime ÷ ad cost ≥ 3×; payback ≥ 100%"],
                   ["3 · Months 2–6", "Completion path, weekly quiz + live habit, last-14-day re-engagement, "
                    "advanced track, receipt pre-check", "r1 lift vs a held-out control group (A/B test)"],
                   ["4 · After pilot", "Scale ads only if phase 2 passes", "Monthly: r1, payback ratio, cost per paying student"]],
                  [2.6 * cm, 6.6 * cm, 6.8 * cm]),
        ]),

        Paragraph("Caveats", H2),
        *bullets([
            "Action lifts are observational model what-ifs with an assumed 30% adoption, not measured effects. "
            "Phase 3 should run as an A/B test before claiming them.",
            "Retention is measured on teacher-brought students; ad students may behave differently (Lever 3).",
            "Bundle periods change what 'retention' means; compare scenarios on platform revenue per student.",
        ]),
    ]

    doc = SimpleDocTemplate(str(PDF), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=2 * cm, title="Platform Profit Plan", author="Idea Crafters")
    doc.build(s, onFirstPage=footer, onLaterPages=footer)
    print(PDF)


if __name__ == "__main__":
    main()
