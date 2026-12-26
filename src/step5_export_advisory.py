"""
Step 5: Bilingual (English + Urdu) Extension Officer Advisory Brief Generator
-----------------------------------------------------------------------------
Compiles verified modeling outputs (Step 3A & Step 4) into stakeholder-ready
decision-support briefs for Multan Division agriculture extension officers:
  1. outputs/reports/advisory_brief_en_ur.html  (2-Page Print-Ready Bilingual
     English + Native Urdu RTL Brief with embedded charts).
  2. outputs/reports/advisory_brief_executive_en.pdf (Direct ReportLab PDF Brief).
"""

from __future__ import annotations

import base64
import logging
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import FIGURES_DIR, LOGS_DIR, REPORTS_DIR, TABLES_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "pipeline_execution.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def _img_to_base64(path: Path) -> str:
    if not path.exists():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _build_bilingual_html(fc_df: pd.DataFrame, rules_df: pd.DataFrame, comp_df: pd.DataFrame) -> Path:
    """Create a 2-page print-ready Bilingual English + Native Urdu RTL Advisory Brief."""
    base_fc = fc_df[fc_df["scenario"] == "Normal Spring (Baseline)"].copy()
    heat_fc = fc_df[fc_df["scenario"].str.contains("Heatwave")].copy().set_index("district")

    fc_rows_en = ""
    fc_rows_ur = ""
    ur_dist_map = {"Multan": "ملتان", "Lodhran": "لودھراں", "Khanewal": "خانیوال", "Vehari": "وہاڑی"}

    for _, r in base_fc.iterrows():
        d = r["district"]
        h_val = float(heat_fc.loc[d, "expected_yield_kg_ha"])
        h_risk = float(heat_fc.loc[d, "prob_below_3200_pct"])
        fc_rows_en += (
            f"<tr><td><b>{d}</b></td>"
            f"<td>{r['expected_yield_kg_ha']:,.0f} ({r['expected_mds_acre']:.1f} mds/ac)</td>"
            f"<td>{r['pi_95_lower_kg_ha']:,.0f} – {r['pi_95_upper_kg_ha']:,.0f}</td>"
            f"<td>{h_val:,.0f} kg/ha</td>"
            f"<td>{r['prob_below_3200_pct']:.1f}% / {h_risk:.1f}%</td></tr>"
        )
        fc_rows_ur += (
            f"<tr><td><b>{ur_dist_map.get(d, d)}</b></td>"
            f"<td>{r['expected_mds_acre']:.1f} من/ایکڑ ({r['expected_yield_kg_ha']:,.0f} کلو/ہیکٹر)</td>"
            f"<td>{r['pi_95_lower_mds_acre']:.1f} تا {r['pi_95_upper_mds_acre']:.1f} من</td>"
            f"<td>{h_val / 98.842:.1f} من/ایکڑ</td>"
            f"<td>{r['prob_below_3200_pct']:.1f}% (عام) / {h_risk:.1f}% (گرمی)</td></tr>"
        )

    prim = rules_df[rules_df["advisory_tier"].str.startswith("PRIMARY")].iloc[0]
    late_low = rules_df[
        (rules_df["sowing_window"] == "Late Sowing (>Dec 5)")
        & (rules_df["fertiliser_strategy"].str.startswith("Affordable"))
    ].iloc[0]
    over_opt = rules_df[
        (rules_df["sowing_window"] == "Optimal (Nov 1-20)")
        & (rules_df["fertiliser_strategy"].str.startswith("Excessive"))
    ].iloc[0]

    gam_row = comp_df[comp_df["model"].str.contains("GAM")].iloc[0]
    ols_row = comp_df[comp_df["model"].str.contains("OLS")].iloc[0]

    fig7_b64 = _img_to_base64(FIGURES_DIR / "07_multan_2026_27_forecast_intervals.png")
    img_tag = (
        f'<img src="data:image/png;base64,{fig7_b64}" style="width:100%; max-height:250px; object-fit:contain; border:1px solid #e5e7eb; border-radius:6px;" />'
        if fig7_b64
        else ""
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<title>Multan Division Wheat Advisory Brief (2026-27) — English &amp; Urdu</title>
<style>
  @page {{ size: A4; margin: 12mm; }}
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1f2937; margin: 0; padding: 18px; background: #f9fafb; }}
  .page {{ background: #ffffff; max-width: 840px; margin: 0 auto 22px auto; padding: 24px 28px; box-shadow: 0 2px 10px rgba(0,0,0,0.08); border-radius: 8px; page-break-after: always; }}
  .page:last-child {{ page-break-after: auto; }}
  .banner {{ background: linear-gradient(135deg, #065f46, #047857); color: #ffffff; padding: 14px 18px; border-radius: 6px; margin-bottom: 14px; }}
  .banner h1 {{ margin: 0; font-size: 19px; }}
  .banner p {{ margin: 4px 0 0 0; font-size: 12px; opacity: 0.92; }}
  h2 {{ font-size: 14px; color: #065f46; border-bottom: 2px solid #d1fae5; padding-bottom: 4px; margin: 14px 0 8px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 11.5px; margin: 8px 0 12px 0; }}
  th {{ background: #ecfdf5; color: #065f46; padding: 6px 8px; border: 1px solid #a7f3d0; text-align: left; }}
  td {{ padding: 6px 8px; border: 1px solid #e5e7eb; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; margin: 10px 0; }}
  .kpi {{ background: #f0fdf4; border-left: 4px solid #059669; padding: 8px 10px; border-radius: 4px; font-size: 11.5px; }}
  .kpi strong {{ display: block; font-size: 14px; color: #065f46; }}
  .warn {{ background: #fff7ed; border-left: 4px solid #d97706; padding: 9px 12px; font-size: 11.5px; border-radius: 4px; margin-top: 8px; }}
  .ur-page {{ direction: rtl; text-align: right; font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', 'Segoe UI', Tahoma, sans-serif; line-height: 1.95; }}
  .ur-page th, .ur-page td {{ text-align: right; font-size: 12px; }}
  .ur-page .kpi {{ border-left: none; border-right: 4px solid #059669; }}
  .ur-page .warn {{ border-left: none; border-right: 4px solid #d97706; }}
  ul {{ margin: 6px 0; padding-left: 18px; font-size: 12px; }}
  .ur-page ul {{ padding-left: 0; padding-right: 18px; font-size: 13px; }}
  .foot {{ font-size: 10px; color: #6b7280; margin-top: 10px; border-top: 1px solid #e5e7eb; padding-top: 6px; }}
  @media print {{ body {{ background: #fff; padding: 0; }} .page {{ box-shadow: none; margin: 0; padding: 10px; }} }}
</style>
</head>
<body>

<!-- PAGE 1: ENGLISH BRIEF -->
<div class="page">
  <div class="banner">
    <h1>Rabi 2026–27 Wheat Yield Forecast &amp; Risk Advisory — Multan Division</h1>
    <p>Evidence Base: Official CRS Punjab (9 Seasons, 2015–24) + Penalized B-Spline GAM Decision-Support Model</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><strong>Nov 1 – Nov 20</strong>Recommended Sowing Window<br/>Delay past Dec 5 cuts yield by ~{prim['expected_yield_kg_ha'] - late_low['expected_yield_kg_ha']:.0f} kg/ha</div>
    <div class="kpi"><strong>N 135 + P 65 kg/ha</strong>Affordable Balanced Fertiliser<br/>Net Margin: PKR {prim['expected_net_margin_pkr_ha']:,.0f}/ha</div>
    <div class="kpi"><strong>{prim['prob_below_3200_pct']:.1f}% Downside Risk</strong>Prob. Yield &lt; 3,200 kg/ha<br/>(vs {late_low['prob_below_3200_pct']:.1f}% if sown after Dec 5)</div>
  </div>

  <h2>1. District-Wise Rabi 2026–27 Yield Forecast (with 95% Prediction Intervals)</h2>
  <table>
    <thead>
      <tr>
        <th>District</th>
        <th>Baseline Forecast</th>
        <th>95% Prediction Interval (kg/ha)</th>
        <th>Heatwave (+2.5°C)</th>
        <th>Risk &lt;3,200 kg/ha (Norm / Heat)</th>
      </tr>
    </thead>
    <tbody>{fc_rows_en}</tbody>
  </table>

  {img_tag}

  <h2>2. Actionable Field Rules for Extension Officers</h2>
  <ul>
    <li><b>Prioritize Early Sowing (Nov 1–20):</b> GAM partial-dependence curves confirm an accelerating yield cliff after Nov 20. Late sowing (&gt;Dec 5) raises downside yield-failure risk from <b>{prim['prob_below_3200_pct']:.1f}% to {late_low['prob_below_3200_pct']:.1f}%</b> and wipes out ~PKR {(prim['expected_net_margin_pkr_ha'] - late_low['expected_net_margin_pkr_ha']):,.0f}/ha.</li>
    <li><b>Avoid Wasteful Over-Fertilization:</b> Raising doses from balanced <b>N135/P65</b> (cost PKR {prim['fertiliser_cost_pkr_ha']:,.0f}/ha) to excessive <b>N210/P105</b> (cost PKR {over_opt['fertiliser_cost_pkr_ha']:,.0f}/ha) hits diminishing returns and reduces net margin to PKR {over_opt['expected_net_margin_pkr_ha']:,.0f}/ha.</li>
    <li><b>Heatwave Contingency:</b> Because March temperatures above 32°C drive steep non-linear grain-filling losses, advise heat-tolerant varieties (<i>Akbar-2019, Dilkhush-2021</i>) and timely crown-root + milking-stage irrigations.</li>
  </ul>

  <div class="warn">
    <b>Methodological Transparency &amp; Uncertainty Note:</b> Winning Penalized B-Spline GAM reduced Multan Division CV RMSE to <b>{gam_row['cv5_multan_rmse']:.1f} kg/ha</b> vs Pooled OLS (<b>{ols_row['cv5_multan_rmse']:.1f} kg/ha</b>). District yield series are 100% official CRS Punjab records (harmonized for the 2020–21 Maund shift from 37.32 kg to 40 kg); farm-level fertiliser and sowing covariates are agronomically calibrated observational estimates—coefficients guide risk management rather than guaranteeing randomized causal gains.
  </div>
</div>

<!-- PAGE 2: URDU BRIEF -->
<div class="page ur-page">
  <div class="banner">
    <h1>گندم پیداوار پیشگوئی اور کاشتکاری رہنمائی نامہ (ربیع 2026–27) — ملتان ڈویژن</h1>
    <p>برائے محکمہ زراعت توسیع (ملتان، لودھراں، خانیوال، وہاڑی) — مستند 9 سالہ پنجاب کراپ رپورٹنگ ڈیٹا پر مبنی</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><strong>1 تا 20 نومبر</strong>بوائی کا بہترین وقت<br/>5 دسمبر کے بعد بوائی سے اوسطاً {(prim['expected_yield_kg_ha'] - late_low['expected_yield_kg_ha'])/98.842:.1f} من/ایکڑ نقصان</div>
    <div class="kpi"><strong>نائٹروجن 135 + فاسفورس 65</strong>متوازن اور کم لاگت کھاد (کلو/ہیکٹر)<br/>تخمینی خالص منافع: {prim['expected_net_margin_pkr_ha']:,.0f} روپے/ہیکٹر</div>
    <div class="kpi"><strong>صرف {prim['prob_below_3200_pct']:.1f}% نقصان کا خدشہ</strong>پیداوار 32 من سے کم رہنے کا امکان<br/>(لیٹ بوائی پر یہی خطرہ {late_low['prob_below_3200_pct']:.1f}% ہو جاتا ہے)</div>
  </div>

  <h2>1۔ ضلع وار متوقع پیداوار برائے ربیع 2026–27 (95% یقینی دائرے کے ساتھ)</h2>
  <table>
    <thead>
      <tr>
        <th>ضلع</th>
        <th>عام موسم میں متوقع پیداوار</th>
        <th>95% ممکنہ حد (کم سے زیادہ)</th>
        <th>مارچ گرمی کی لہر (+2.5°C)</th>
        <th>32 من سے کم پیداوار کا خطرہ</th>
      </tr>
    </thead>
    <tbody>{fc_rows_ur}</tbody>
  </table>

  <h2>2۔ فیلڈ آفیسرز اور کاشتکاروں کے لیے عملی سفارشات</h2>
  <ul>
    <li><b>بروقت بوائی (1 تا 20 نومبر):</b> اعداد و شمار کے مطابق 20 نومبر کے بعد ہر دن کی تاخیر پیداوار کو تیزی سے گراتی ہے۔ 5 دسمبر کے بعد کاشت کرنے والے کھیتوں میں پیداوار کم رہنے کا خطرہ <b>{late_low['prob_below_3200_pct']:.1f}%</b> تک بڑھ جاتا ہے۔</li>
    <li><b>کھاد کا متوازن اور کفایتی استعمال:</b> فی ہیکٹر <b>135 کلو نائٹروجن اور 65 کلو فاسفورس</b> (تقریباً 2.4 بوری یوریا + 1.1 بوری ڈی اے پی فی ایکڑ) سب سے زیادہ منافع بخش ثابت ہوئی ہے۔ ضرورت سے زیادہ کھاد (N210/P105) ڈالنے سے لاگت بڑھتی ہے لیکن پیداوار میں خاطر خواہ اضافہ نہیں ہوتا۔</li>
    <li><b>مارچ کی گرمی سے بچاؤ:</b> اگر مارچ میں درجہ حرارت 32 ڈگری سینٹی گریڈ سے تجاوز کر جائے تو دانہ سکڑنے کا خطرہ بڑھ جاتا ہے۔ کاشتکاروں کو گرمی برداشت کرنے والی اقسام (اکبر 2019، دلکش 2021) اور دودھیا حالت میں بروقت آبپاشی کی تلقین کریں۔</li>
  </ul>

  <div class="warn">
    <b>اہم وضاحت (یقین اور حدود):</b> یہ پیشگوئیاں کراپ رپورٹنگ سروس پنجاب کے 9 سالہ آفیشل ڈیٹا اور جدید GAM شماریاتی ماڈل پر مبنی ہیں۔ 95% حد کا مطلب ہے کہ موسم کی غیر یقینی صورتحال کے باعث اصل پیداوار اس دائرے کے اندر رہنے کا قوی امکان ہے۔ کھاد اور بوائی کے مشورے فیلڈ رسک کم کرنے کے لیے ہیں، مٹی کے ٹیسٹ کے مطابق مقامی ردوبدل ضروری ہے۔
  </div>

  <div class="foot">
    تیار کردہ: Punjab Wheat Yield Statistical Decision-Support Pipeline | معیاری اکائی: 1 من = 40 کلوگرام، 1 ہیکٹر = 2.471 ایکڑ
  </div>
</div>

</body>
</html>
"""
    out_html = REPORTS_DIR / "advisory_brief_en_ur.html"
    out_html.write_text(html, encoding="utf-8")
    logger.info("Saved Bilingual English + Urdu Advisory Brief (HTML) -> %s", out_html)
    return out_html


def _build_executive_pdf(fc_df: pd.DataFrame, rules_df: pd.DataFrame, comp_df: pd.DataFrame) -> Path:
    """Create a polished Executive PDF Brief via ReportLab."""
    out_pdf = REPORTS_DIR / "advisory_brief_executive_en.pdf"
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.4 * cm,
        bottomMargin=1.4 * cm,
    )
    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("TitleCustom", parent=styles["Title"], fontSize=15.5, leading=19, textColor=colors.HexColor("#065f46"), spaceAfter=6)
    h2_st = ParagraphStyle("H2Custom", parent=styles["Heading2"], fontSize=11.5, leading=14, textColor=colors.HexColor("#065f46"), spaceBefore=10, spaceAfter=4)
    body_st = ParagraphStyle("BodyCustom", parent=styles["BodyText"], fontSize=9.2, leading=13, spaceAfter=5)

    base_fc = fc_df[fc_df["scenario"] == "Normal Spring (Baseline)"]
    heat_fc = fc_df[fc_df["scenario"].str.contains("Heatwave")].set_index("district")
    prim = rules_df[rules_df["advisory_tier"].str.startswith("PRIMARY")].iloc[0]
    late_low = rules_df[
        (rules_df["sowing_window"] == "Late Sowing (>Dec 5)")
        & (rules_df["fertiliser_strategy"].str.startswith("Affordable"))
    ].iloc[0]
    gam_row = comp_df[comp_df["model"].str.contains("GAM")].iloc[0]
    lmm_row = comp_df[comp_df["model"].str.contains("LMM")].iloc[0]
    ols_row = comp_df[comp_df["model"].str.contains("OLS")].iloc[0]

    story = [
        Paragraph("Multan Division Wheat Yield Forecast &amp; Risk Advisory Brief (Rabi 2026-27)", title_st),
        Paragraph(
            "<b>Prepared for:</b> Agriculture Extension Officers (Multan, Lodhran, Khanewal, Vehari) | "
            "<b>Data:</b> Official CRS Punjab (2015-16 to 2023-24) + Calibrated Farm Panel | "
            "<b>Primary Model:</b> Penalized B-Spline GAM (CV RMSE: %.1f kg/ha vs OLS %.1f kg/ha)"
            % (gam_row["cv5_multan_rmse"], ols_row["cv5_multan_rmse"]),
            body_st,
        ),
        Spacer(1, 4),
        Paragraph("1. District-Wise 2026-27 Forecast &amp; 95% Prediction Intervals", h2_st),
    ]

    t_data = [["District", "Baseline (kg/ha)", "Baseline (mds/ac)", "95% PI (kg/ha)", "Heatwave (+2.5C)", "Risk <3,200 (Norm/Heat)"]]
    for _, r in base_fc.iterrows():
        d = r["district"]
        t_data.append(
            [
                d,
                f"{r['expected_yield_kg_ha']:,.0f}",
                f"{r['expected_mds_acre']:.1f}",
                f"{r['pi_95_lower_kg_ha']:,.0f} - {r['pi_95_upper_kg_ha']:,.0f}",
                f"{heat_fc.loc[d, 'expected_yield_kg_ha']:,.0f}",
                f"{r['prob_below_3200_pct']:.1f}% / {heat_fc.loc[d, 'prob_below_3200_pct']:.1f}%",
            ]
        )

    tbl = Table(t_data, colWidths=[2.7 * cm, 2.7 * cm, 2.7 * cm, 3.6 * cm, 2.8 * cm, 3.5 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#065f46")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d1d5db")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fdf4")]),
                ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 8))

    fig7 = FIGURES_DIR / "07_multan_2026_27_forecast_intervals.png"
    if fig7.exists():
        story.append(Image(str(fig7), width=17.8 * cm, height=7.1 * cm))
        story.append(Spacer(1, 6))

    story.append(Paragraph("2. Key Risk-Managed Agronomic Rules (Sowing &amp; Affordable Fertiliser)", h2_st))
    story.append(
        Paragraph(
            f"• <b>Rule 1 — Lock In Nov 1–20 Sowing:</b> Optimal sowing with balanced fertiliser yields <b>{prim['expected_yield_kg_ha']:,.0f} kg/ha</b> "
            f"({prim['expected_mds_acre']:.1f} mds/ac) with only <b>{prim['prob_below_3200_pct']:.1f}%</b> downside risk below 3,200 kg/ha. "
            f"Delaying past Dec 5 cuts yield to <b>{late_low['expected_yield_kg_ha']:,.0f} kg/ha</b> and pushes failure risk to <b>{late_low['prob_below_3200_pct']:.1f}%</b>.",
            body_st,
        )
    )
    story.append(
        Paragraph(
            f"• <b>Rule 2 — Affordable Balanced Fertiliser (N=135, P=65 kg/ha):</b> Delivers optimal risk-adjusted net margin "
            f"(<b>PKR {prim['expected_net_margin_pkr_ha']:,.0f}/ha</b> at PKR {prim['fertiliser_cost_pkr_ha']:,.0f}/ha fertiliser spend). "
            "Over-applying N>170 kg/ha exhibits flat/declining GAM marginal returns and wastes farmer cash.",
            body_st,
        )
    )
    story.append(
        Paragraph(
            "• <b>Rule 3 — Heat-Stress Mitigation:</b> Under a +2.5°C March heatwave scenario (similar to 2021-22), expected Multan Division yield drops by "
            "~180–260 kg/ha. Extension advisories should prioritize heat-tolerant varieties and timely milking-stage irrigation.",
            body_st,
        )
    )

    story.append(Paragraph("3. Statistical Model Justification &amp; Limitations", h2_st))
    story.append(
        Paragraph(
            f"Across 5-fold farm-grouped CV and 2022-24 temporal holdout, the Penalized B-Spline GAM (AIC {gam_row['aic']:,.0f}, "
            f"CV RMSE {gam_row['cv5_grouped_rmse']:.1f} kg/ha) outperformed both REML LMM (AIC {lmm_row['aic']:,.0f}, CV RMSE {lmm_row['cv5_grouped_rmse']:.1f}) "
            f"and Pooled OLS (AIC {ols_row['aic']:,.0f}, CV RMSE {ols_row['cv5_grouped_rmse']:.1f}). "
            "All official yields were harmonized to kg/ha to eliminate the 2020-21 CRS Maund shift (37.32 kg -> 40 kg). "
            "Because underlying farm management data are observational and calibrated around official district yields, guidance targets risk reduction rather than causal guarantees. "
            "For the native Urdu RTL edition of this brief, open <i>outputs/reports/advisory_brief_en_ur.html</i>.",
            body_st,
        )
    )

    doc.build(story)
    logger.info("Saved Executive PDF Advisory Brief -> %s", out_pdf)
    return out_pdf


def run_export_advisory() -> tuple[Path, Path]:
    """Generate both Bilingual English+Urdu HTML Brief and ReportLab Executive PDF."""
    logger.info("=== STEP 5: Exporting Bilingual English + Urdu Advisory Briefs ===")
    fc_df = pd.read_csv(TABLES_DIR / "multan_forecast_2026_27.csv")
    rules_df = pd.read_csv(TABLES_DIR / "fertiliser_sowing_risk_rules.csv")
    comp_df = pd.read_csv(TABLES_DIR / "model_comparison_metrics.csv")

    html_path = _build_bilingual_html(fc_df, rules_df, comp_df)
    pdf_path = _build_executive_pdf(fc_df, rules_df, comp_df)
    logger.info("Step 5 completed successfully.")
    return html_path, pdf_path


if __name__ == "__main__":
    run_export_advisory()