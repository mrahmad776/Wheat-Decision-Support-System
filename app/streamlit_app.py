"""
Multan Division Wheat Yield Decision-Support System (Streamlit UI)
------------------------------------------------------------------
Editorial, print-inspired agronomic interface built for Punjab Agriculture
Extension Officers. Fully responsive across desktop and mobile devices, and
immune to OS dark-mode color-inversion bugs on Streamlit Community Cloud.

Run locally:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import pickle
import sys
from datetime import date, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from config.settings import (
    ACRES_PER_HECTARE,
    FIGURES_DIR,
    LOGS_DIR,
    MAUND_METRIC_KG,
    MULTAN_DIVISION_DISTRICTS,
    PROCESSED_DIR,
    REPORTS_DIR,
    TABLES_DIR,
)

MODELS_DIR = getattr(settings, "MODELS_DIR", settings.OUTPUT_DIR / "models")
NITROGEN_PKR_PER_KG = getattr(settings, "NITROGEN_PKR_PER_KG", 200.0)
PHOSPHORUS_PKR_PER_KG = getattr(settings, "PHOSPHORUS_PKR_PER_KG", 522.0)
WHEAT_SUPPORT_PRICE_PKR_PER_KG = getattr(settings, "WHEAT_SUPPORT_PRICE_PKR_PER_KG", 97.5)
KG_PER_MAUND_ACRE = MAUND_METRIC_KG * ACRES_PER_HECTARE
DOWNSIDE_FLOOR_KG_HA = 3200.0

st.set_page_config(
    page_title="Punjab Wheat Yield Decision Support | Multan Division",
    layout="wide",
    initial_sidebar_state="auto",
)

# -----------------------------------------------------------------------------
# EDITORIAL AGRICULTURAL DESIGN SYSTEM (Desktop + Mobile + Dark-Mode Proof)
# - Warm paper canvas (#F6F4EF), crisp 1px hairlines (#D4CFC2), flat surfaces
# - IBM Plex Serif / Sans / Mono typography, sharp 2px geometry, zero emojis
# - Bulletproof segmented editorial nav bar (replaces fragile mobile st.tabs)
# - Explicit dark-ink lock on header Material icons (>> sidebar toggle)
# -----------------------------------------------------------------------------
EDITORIAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Serif:wght@500;600;700&display=swap');

:root {
    color-scheme: light !important;
    --bg-canvas: #F6F4EF;
    --bg-surface: #ECE8DF;
    --bg-card: #FAF8F4;
    --ink-primary: #1B1F1D;
    --ink-secondary: #4D544F;
    --ink-muted: #6C736E;
    --accent-forest: #1E3A2F;
    --accent-ochre: #9A5B13;
    --alert-rust: #8F2D2D;
    --border-hairline: #D4CFC2;
    --primary-color: #1E3A2F;
}

/* Force light canvas & dark ink globally (blocks mobile OS dark-mode bleed) */
html, body, [data-testid="stAppViewContainer"], [data-testid="stMain"], .stApp {
    background-color: var(--bg-canvas) !important;
    color: var(--ink-primary) !important;
    font-family: 'IBM Plex Sans', Georgia, serif !important;
}

/* Header: make top-left sidebar toggle (>>) crisp & unmistakable on mobile */
[data-testid="stHeader"] {
    background-color: var(--bg-canvas) !important;
    border-bottom: none !important;
    height: 2.6rem !important;
}

[data-testid="stHeader"] button,
[data-testid="stHeader"] span,
[data-testid="stHeader"] svg,
[data-testid="stExpandSidebarButton"],
[data-testid="stExpandSidebarButton"] *,
[data-testid="collapsedControl"],
[data-testid="collapsedControl"] *,
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] *,
[data-testid="stIconMaterial"] {
    color: var(--ink-primary) !important;
    fill: var(--ink-primary) !important;
}

[data-testid="stExpandSidebarButton"] button,
[data-testid="collapsedControl"] button {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 2px !important;
}

[data-testid="stDeployButton"],
[data-testid="stAppDeployButton"],
.stAppDeployButton,
[data-testid="stStatusWidget"],
[data-testid="stMainMenu"] {
    display: none !important;
}

/* Main container spacing */
.block-container, [data-testid="stMainBlockContainer"] {
    padding-top: 2.1rem !important;
    padding-bottom: 2.2rem !important;
    padding-left: 2.0rem !important;
    padding-right: 2.0rem !important;
    max-width: 1360px !important;
}

/* SIDEBAR: Light parchment surface + guaranteed dark readable text on ALL devices */
[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div {
    background-color: var(--bg-surface) !important;
    border-right: 1px solid var(--border-hairline) !important;
    color: var(--ink-primary) !important;
}

[data-testid="stSidebarHeader"] {
    height: 2.2rem !important;
    min-height: 2.2rem !important;
    padding: 0.35rem 0.75rem 0 0.75rem !important;
    margin-bottom: 0 !important;
}

[data-testid="stSidebarContent"] {
    padding-top: 0 !important;
}

[data-testid="stSidebarUserContent"] {
    padding-top: 0.15rem !important;
    padding-left: 1.05rem !important;
    padding-right: 1.05rem !important;
    padding-bottom: 3.5rem !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.55rem !important;
}

/* Force dark text on EVERY widget label, caption, radio option, tooltip inside app & sidebar */
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] [data-testid="stRadio"] label p,
[data-testid="stExpander"] summary,
[data-testid="stExpander"] p {
    color: var(--ink-primary) !important;
}

[data-testid="stCaptionContainer"] p {
    color: var(--ink-secondary) !important;
    font-size: 12px !important;
}

/* Force light card styling on Selectboxes & dropdown menus */
[data-testid="stSelectbox"] [data-baseweb="select"] > div,
[data-baseweb="select"] > div {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 2px !important;
    color: var(--ink-primary) !important;
}

[data-baseweb="select"] span,
[data-baseweb="select"] input,
[data-baseweb="select"] svg {
    color: var(--ink-primary) !important;
    fill: var(--ink-primary) !important;
}

[data-baseweb="popover"],
[data-baseweb="popover"] ul,
[data-baseweb="menu"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-hairline) !important;
}

[data-baseweb="menu"] li,
[data-baseweb="menu"] li div,
[role="option"] {
    background-color: var(--bg-card) !important;
    color: var(--ink-primary) !important;
}

[role="option"]:hover,
[role="option"][aria-selected="true"] {
    background-color: var(--bg-surface) !important;
    color: var(--accent-forest) !important;
    font-weight: 600 !important;
}

/* Force Forest Green on ALL Sliders & Sidebar Radio Buttons */
[data-testid="stSlider"] [data-baseweb="slider"] [role="slider"] {
    background-color: var(--accent-forest) !important;
    border: 2px solid var(--accent-forest) !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
    background-color: #D4CFC2 !important;
}

[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div:first-child {
    background-color: var(--accent-forest) !important;
}

[data-testid="stSliderThumbValue"],
[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"] {
    color: var(--accent-forest) !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11.5px !important;
    background: transparent !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child {
    border-color: var(--accent-forest) !important;
    background-color: var(--bg-card) !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] label > div:first-child > div {
    background-color: var(--accent-forest) !important;
}

.sidebar-title {
    font-family: 'IBM Plex Serif', Georgia, serif !important;
    font-size: 17px !important;
    font-weight: 700 !important;
    color: var(--ink-primary) !important;
    margin: 0 0 2px 0 !important;
    line-height: 1.2 !important;
}

.sidebar-desc {
    font-size: 12px;
    color: var(--ink-secondary) !important;
    line-height: 1.4;
    margin-bottom: 6px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border-hairline);
}

.sidebar-section {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.09em;
    color: var(--accent-forest) !important;
    border-top: 1px solid var(--border-hairline);
    padding-top: 8px;
    margin-top: 4px;
}

h1, h2, h3, .editorial-title {
    font-family: 'IBM Plex Serif', Georgia, serif !important;
    color: var(--ink-primary) !important;
    letter-spacing: -0.015em;
}

/* Clean Masthead */
.masthead {
    border-bottom: 1px solid var(--border-hairline);
    padding: 0 0 10px 0;
    margin-bottom: 10px;
}

.masthead-kicker {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--accent-ochre) !important;
    margin-bottom: 3px;
    line-height: 1.35;
}

.masthead-title {
    font-family: 'IBM Plex Serif', Georgia, serif !important;
    font-size: 24px !important;
    font-weight: 700 !important;
    line-height: 1.2 !important;
    color: var(--ink-primary) !important;
    margin: 0 !important;
    padding: 0 !important;
}

.masthead-sub {
    font-size: 12.5px;
    color: var(--ink-secondary) !important;
    margin-top: 4px;
    line-height: 1.45;
}

/* =========================================================================
   BULLETPROOF EDITORIAL NAVIGATION BAR (Main Area st.radio styled as tabs)
   - Desktop: 4 crisp tabs in 1 row
   - Mobile : Clean 2x2 grid - ALL 4 tabs 100% readable, zero black '>' arrow,
              zero faded white text, zero Streamlit red underline
   ========================================================================= */
[data-testid="stMain"] [data-testid="stRadio"] {
    margin-top: 2px !important;
    margin-bottom: 10px !important;
}

[data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] {
    display: grid !important;
    grid-template-columns: repeat(4, minmax(0, 1fr)) !important;
    gap: 6px !important;
    width: 100% !important;
    border-bottom: 1px solid var(--border-hairline);
    padding-bottom: 10px;
}

[data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 2px !important;
    padding: 8px 10px !important;
    margin: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    cursor: pointer !important;
    min-height: 36px !important;
    box-sizing: border-box !important;
}

/* Hide radio circle dot ONLY in main top navigation bar */
[data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
    display: none !important;
}

[data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] p,
[data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] span {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11px !important;
    font-weight: 500 !important;
    text-transform: uppercase !important;
    letter-spacing: 0.04em !important;
    color: var(--ink-primary) !important;
    margin: 0 !important;
    line-height: 1.25 !important;
}

[data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
    background-color: var(--accent-forest) !important;
    border-color: var(--accent-forest) !important;
}

[data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p,
[data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) span {
    color: #F6F4EF !important;
    font-weight: 600 !important;
}

/* 4-Column Architectural KPI Strip (Desktop) -> Clean 2x2 Bordered Grid (Mobile) */
.kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    border: 1px solid var(--border-hairline);
    background-color: var(--bg-card);
    border-radius: 2px;
    margin: 8px 0 16px 0;
    width: 100%;
    box-sizing: border-box;
    overflow: hidden;
}

.kpi-cell {
    padding: 11px 14px;
    border-right: 1px solid var(--border-hairline);
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    min-width: 0;
    box-sizing: border-box;
}

.kpi-cell:last-child {
    border-right: none;
}

.kpi-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: var(--ink-muted) !important;
    margin-bottom: 5px;
    line-height: 1.3;
    overflow-wrap: break-word;
}

.kpi-value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 20px;
    font-weight: 600;
    color: var(--ink-primary) !important;
    line-height: 1.18;
    overflow-wrap: break-word;
}

.kpi-value.forest { color: var(--accent-forest) !important; }
.kpi-value.ochre { color: var(--accent-ochre) !important; }
.kpi-value.rust { color: var(--alert-rust) !important; }

.kpi-note {
    font-size: 11.5px;
    color: var(--ink-secondary) !important;
    margin-top: 4px;
    line-height: 1.35;
}

.panel-box {
    background-color: var(--bg-card);
    border: 1px solid var(--border-hairline);
    border-radius: 2px;
    padding: 12px 14px;
    margin-bottom: 12px;
}

.panel-heading {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--accent-forest) !important;
    border-bottom: 1px solid var(--border-hairline);
    padding-bottom: 5px;
    margin-bottom: 9px;
}

.verdict-banner {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-top: 2px solid var(--accent-forest);
    border-radius: 2px;
    padding: 11px 14px;
    margin-top: 2px;
    font-size: 13px;
    line-height: 1.5;
    color: var(--ink-primary) !important;
}

.verdict-banner.warn {
    border-top-color: var(--alert-rust);
}

.mobile-hint {
    display: none;
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 2px;
    padding: 7px 10px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10.5px;
    color: var(--accent-forest) !important;
    margin-bottom: 10px;
}

.skeleton-bar {
    height: 14px;
    background: #E2DDD2;
    border-radius: 2px;
    margin: 8px 0;
    animation: pulse-tone 1.4s ease-in-out infinite;
}

@keyframes pulse-tone {
    0%, 100% { opacity: 0.55; }
    50% { opacity: 0.95; }
}

.stButton > button, .stDownloadButton > button {
    background-color: var(--accent-forest) !important;
    color: #F6F4EF !important;
    border: 1px solid var(--accent-forest) !important;
    border-radius: 2px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 11.5px !important;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 7px 14px !important;
}

[data-testid="stDataFrame"] {
    border: 1px solid var(--border-hairline);
    border-radius: 2px;
}

[data-testid="stExpander"] {
    background-color: var(--bg-card) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 2px !important;
}

.footer-legal {
    border-top: 1px solid var(--border-hairline);
    margin-top: 22px;
    padding-top: 12px;
    padding-bottom: 36px;
    font-size: 12px;
    color: var(--ink-muted) !important;
}

/* =========================================================================
   TABLET & MOBILE RESPONSIVE BREAKPOINTS (Zero Overflow, Clean 2x2 Grids)
   ========================================================================= */
@media (max-width: 900px) {
    .kpi-strip {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .kpi-cell {
        border-right: 1px solid var(--border-hairline);
        border-bottom: 1px solid var(--border-hairline);
    }
    .kpi-cell:nth-child(2n) {
        border-right: none;
    }
    .kpi-cell:nth-last-child(-n+2) {
        border-bottom: none;
    }
}

@media (max-width: 640px) {
    .block-container, [data-testid="stMainBlockContainer"] {
        padding-top: 2.7rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
        padding-bottom: 4.5rem !important;
    }
    .mobile-hint {
        display: block;
    }
    .masthead-kicker {
        font-size: 9.5px;
        letter-spacing: 0.08em;
    }
    .masthead-title {
        font-size: 20px !important;
        line-height: 1.22 !important;
    }
    .masthead-sub {
        font-size: 12px;
    }
    /* Clean 2x2 Navigation Grid on Mobile - all 4 options crystal clear & tappable */
    [data-testid="stMain"] [data-testid="stRadio"] [role="radiogroup"] {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        gap: 6px !important;
        padding-bottom: 8px;
    }
    [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] {
        padding: 8px 6px !important;
        min-height: 38px !important;
    }
    [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] p,
    [data-testid="stMain"] [data-testid="stRadio"] label[data-baseweb="radio"] span {
        font-size: 10px !important;
        letter-spacing: 0.03em !important;
    }
    .kpi-cell {
        padding: 10px 10px;
    }
    .kpi-label {
        font-size: 9px;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 16px;
    }
    .kpi-note {
        font-size: 10.5px;
    }
    .verdict-banner {
        font-size: 12.5px;
        padding: 10px 12px;
    }
}
</style>
"""
st.markdown(EDITORIAL_CSS, unsafe_allow_html=True)

plt.rcParams.update(
    {
        "figure.facecolor": "#FAF8F4",
        "axes.facecolor": "#FAF8F4",
        "axes.edgecolor": "#B8B2A4",
        "axes.labelcolor": "#1B1F1D",
        "xtick.color": "#4D544F",
        "ytick.color": "#4D544F",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "sans-serif",
    }
)


@st.cache_resource
def load_model_bundle() -> dict:
    bundle_path = MODELS_DIR / "gam_model_bundle.pkl"
    if not bundle_path.exists():
        raise FileNotFoundError(
            "Missing gam_model_bundle.pkl. Run python run_pipeline.py first."
        )
    with open(bundle_path, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_artifacts() -> dict[str, pd.DataFrame]:
    fc_path = TABLES_DIR / "multan_forecast_2026_27.csv"
    if not fc_path.exists():
        fc_path = TABLES_DIR / "multan_forecast_2024_25.csv"
    return {
        "crs": pd.read_csv(PROCESSED_DIR / "punjab_wheat_official_2015_2024.csv"),
        "master": pd.read_csv(PROCESSED_DIR / "farm_panel_clean_master.csv"),
        "comp": pd.read_csv(TABLES_DIR / "model_comparison_metrics.csv"),
        "diag": pd.read_csv(TABLES_DIR / "diagnostics_vif_normality.csv"),
        "forecast": pd.read_csv(fc_path),
        "rules": pd.read_csv(TABLES_DIR / "fertiliser_sowing_risk_rules.csv"),
        "audit": pd.read_csv(TABLES_DIR / "experimental_design_audit.csv"),
        "log": pd.read_csv(LOGS_DIR / "reconciliation_log.csv"),
    }


def simulate_field_prediction(
    bundle: dict,
    district: str,
    soil_type: str,
    sowing_offset: int,
    nitrogen: float,
    phosphorus: float,
    march_temp: float,
    rainfall: float,
    irrigations: int,
    n_draws: int = 2000,
) -> dict:
    """Run live GAM prediction + Monte Carlo 95% Prediction Interval for Rabi 2026-27."""
    gam_bundle = bundle["gam_bundle"]
    gam_res = gam_bundle["result"]
    lin_cols = gam_bundle["lin_columns"]
    smooth_cols = bundle["smooth_cols"]
    bounds = gam_bundle["smooth_bounds"]
    sigma_pred = float(
        np.sqrt(max(bundle.get("gam_resid_sd", 265.0), bundle.get("gam_cv_rmse", 282.0)) ** 2 + 2 * (55.0 ** 2))
    )

    row = pd.DataFrame(
        [
            {
                "district": district,
                "soil_type": soil_type,
                "irrigation_count": float(irrigations),
                "time_idx": 9.35,  # Damped 3-step horizon (2023-24 -> 2026-27, phi=0.65)
                "nitrogen_kg_ha": float(nitrogen),
                "phosphorus_kg_ha": float(phosphorus),
                "sowing_days_after_nov1": float(sowing_offset),
                "march_max_temp_c": float(march_temp),
                "seasonal_rainfall_mm": float(rainfall),
            }
        ]
    )

    lin = pd.DataFrame(index=row.index)
    lin["const"] = 1.0
    lin["irrigation_count"] = row["irrigation_count"]
    lin["time_idx"] = row["time_idx"]
    lin = pd.concat(
        [
            lin,
            pd.get_dummies(row["soil_type"], prefix="soil", dtype=float),
            pd.get_dummies(row["district"], prefix="dist", dtype=float),
        ],
        axis=1,
    ).reindex(columns=lin_cols, fill_value=0.0)

    x_sm = row[smooth_cols].astype(float).copy()
    for col, (lo, hi) in bounds.items():
        x_sm[col] = x_sm[col].clip(lo, hi)

    sf = gam_res.get_prediction(exog=lin, exog_smooth=x_sm).summary_frame(alpha=0.05)
    mu = float(sf["mean"].iloc[0])
    se = float(sf["mean_se"].iloc[0])
    total_sd = float(np.sqrt(se ** 2 + sigma_pred ** 2))

    rng = np.random.default_rng(42)
    draws = np.clip(rng.normal(mu, total_sd, size=n_draws), 1200.0, 5800.0)

    fert_cost = nitrogen * NITROGEN_PKR_PER_KG + phosphorus * PHOSPHORUS_PKR_PER_KG
    expected_margin = mu * WHEAT_SUPPORT_PRICE_PKR_PER_KG - fert_cost
    p10_yield = float(np.percentile(draws, 10.0))

    return {
        "mean_kg": mu,
        "mean_mds": mu / KG_PER_MAUND_ACRE,
        "pi_low_kg": float(np.percentile(draws, 2.5)),
        "pi_high_kg": float(np.percentile(draws, 97.5)),
        "p10_kg": p10_yield,
        "risk_below_3200": float(np.mean(draws < DOWNSIDE_FLOOR_KG_HA) * 100.0),
        "fert_cost_pkr": fert_cost,
        "net_margin_pkr": expected_margin,
        "draws": draws,
    }


def render_skeleton_placeholder():
    """Render an unobtrusive editorial loading skeleton while computing."""
    holder = st.empty()
    holder.markdown(
        """
        <div class="panel-box">
            <div class="panel-heading">Computing GAM Predictive Distribution</div>
            <div class="skeleton-bar" style="width: 72%;"></div>
            <div class="skeleton-bar" style="width: 94%;"></div>
            <div class="skeleton-bar" style="width: 58%;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return holder


def main() -> None:
    try:
        bundle = load_model_bundle()
        data = load_artifacts()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()

    st.markdown(
        """
        <div class="masthead">
            <div class="masthead-kicker">Directorate of Agriculture Reference | Multan Division Decision Support</div>
            <h1 class="masthead-title">Punjab Wheat Yield Modeling &amp; Seasonal Risk Advisory</h1>
            <div class="masthead-sub">
                Official 9-Season CRS Punjab Records (2015-16 to 2023-24) paired with Penalized B-Spline GAM Uncertainty Forecasting
            </div>
        </div>
        <div class="mobile-hint">
            Tip: Tap the top-left menu arrow to adjust District, Sowing Date, Fertiliser, and March Weather inputs.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-title">Field Scenario Inputs</div>
            <div class="sidebar-desc">Configure district, sowing date, fertiliser budget, and March outlook.</div>
            """,
            unsafe_allow_html=True,
        )

        district = st.selectbox("District (Multan Division)", MULTAN_DIVISION_DISTRICTS, index=0)
        soil_type = st.selectbox("Soil Texture", ["Silt Loam", "Clay Loam", "Loam", "Sandy Loam"], index=0)

        sow_offset = st.slider(
            "Sowing Offset (Days After Nov 1)",
            min_value=-5,
            max_value=45,
            value=12,
            step=1,
            help="Optimal window for irrigated South Punjab is Nov 1 to Nov 20 (offsets 0 to 20).",
        )
        sow_cal = (date(2026, 11, 1) + timedelta(days=sow_offset)).strftime("%d %b %Y")
        st.caption(f"Sowing date: {sow_cal}")

        nitrogen = st.slider("Nitrogen Applied (kg/ha)", 40, 220, 135, 5)
        phosphorus = st.slider("Phosphorus Applied (kg/ha)", 20, 115, 65, 5)
        irrigations = st.slider("Seasonal Irrigations", 2, 6, 4, 1)

        st.markdown('<div class="sidebar-section">Spring Weather Outlook</div>', unsafe_allow_html=True)
        weather_preset = st.radio(
            "March Temperature Scenario",
            ["Normal Spring (31.8 C)", "Heatwave Stress (34.6 C)", "Cool Spring (30.5 C)", "Custom"],
            index=0,
            label_visibility="collapsed",
        )
        if weather_preset.startswith("Normal"):
            march_temp, rainfall = 31.8, 45.0
        elif weather_preset.startswith("Heatwave"):
            march_temp, rainfall = 34.6, 32.0
        elif weather_preset.startswith("Cool"):
            march_temp, rainfall = 30.5, 54.0
        else:
            march_temp = st.slider("March Mean Max Temp (C)", 27.0, 37.5, 32.0, 0.2)
            rainfall = st.slider("Seasonal Rainfall (mm)", 15.0, 120.0, 45.0, 5.0)

        st.caption("Metric std: 1 Maund = 40 kg | Wheat price: PKR 97.5/kg")

    # Bulletproof 4-Section Editorial Nav (1x4 desktop, 2x2 mobile, zero hidden tabs)
    active_section = st.radio(
        "Section Navigation",
        [
            "Risk Simulator",
            "2026-27 Forecasts",
            "Model Benchmarks",
            "Audit & Briefs",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    # =========================================================================
    # SECTION 1: LIVE FIELD RISK SIMULATOR
    # =========================================================================
    if active_section == "Risk Simulator":
        skeleton = render_skeleton_placeholder()
        sim = simulate_field_prediction(
            bundle=bundle,
            district=district,
            soil_type=soil_type,
            sowing_offset=sow_offset,
            nitrogen=float(nitrogen),
            phosphorus=float(phosphorus),
            march_temp=float(march_temp),
            rainfall=float(rainfall),
            irrigations=int(irrigations),
        )
        skeleton.empty()

        risk_cls = "rust" if sim["risk_below_3200"] >= 15.0 else ("ochre" if sim["risk_below_3200"] >= 6.0 else "forest")

        st.markdown(
            f"""
            <div class="kpi-strip">
                <div class="kpi-cell">
                    <div class="kpi-label">Expected Yield</div>
                    <div class="kpi-value forest">{sim['mean_kg']:,.0f} kg/ha</div>
                    <div class="kpi-note">{sim['mean_mds']:.1f} maunds / acre (40 kg std)</div>
                </div>
                <div class="kpi-cell">
                    <div class="kpi-label">95% Yield Range</div>
                    <div class="kpi-value">{sim['pi_low_kg']:,.0f}&ndash;{sim['pi_high_kg']:,.0f}</div>
                    <div class="kpi-note">P10 floor: {sim['p10_kg']:,.0f} kg/ha</div>
                </div>
                <div class="kpi-cell">
                    <div class="kpi-label">Risk (&lt;3,200 kg/ha)</div>
                    <div class="kpi-value {risk_cls}">{sim['risk_below_3200']:.1f}%</div>
                    <div class="kpi-note">Prob. below break-even yield</div>
                </div>
                <div class="kpi-cell">
                    <div class="kpi-label">Net Margin / Ha</div>
                    <div class="kpi-value">PKR {sim['net_margin_pkr']:,.0f}</div>
                    <div class="kpi-note">Fertiliser: PKR {sim['fert_cost_pkr']:,.0f} / ha</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_left, col_right = st.columns([1.35, 1.0], gap="large")

        with col_left:
            st.markdown('<div class="panel-heading">Predictive Yield Distribution (2,000 Monte Carlo Draws)</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(7.0, 3.6))
            ax.hist(sim["draws"], bins=32, color="#1E3A2F", alpha=0.82, edgecolor="#FAF8F4", linewidth=0.6)
            ax.axvline(sim["mean_kg"], color="#9A5B13", linewidth=2.3, label=f"Expected Mean ({sim['mean_kg']:,.0f} kg/ha)")
            ax.axvline(DOWNSIDE_FLOOR_KG_HA, color="#8F2D2D", linestyle="--", linewidth=1.9, label="Break-Even Floor (3,200 kg/ha)")
            ax.axvspan(sim["pi_low_kg"], sim["pi_high_kg"], color="#D4CFC2", alpha=0.35, label="95% Prediction Interval")
            ax.set_xlabel("Simulated Farm Yield (kg / ha)", fontsize=10.0)
            ax.set_ylabel("Simulation Count", fontsize=10.0)
            ax.tick_params(axis="both", labelsize=9.2)
            ax.legend(loc="upper left", frameon=True, facecolor="#FAF8F4", edgecolor="#D4CFC2", fontsize=8.8)
            ax.grid(True, axis="y", linestyle=":", color="#D4CFC2")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with col_right:
            st.markdown('<div class="panel-heading">Extension Officer Field Interpretation</div>', unsafe_allow_html=True)
            is_late = sow_offset > 20
            is_over_n = nitrogen > 165
            is_hot = march_temp >= 33.5

            advisory_lines = []
            if is_late:
                advisory_lines.append(
                    f"Sowing on {sow_cal} falls past the Nov 20 optimal cutoff. Late planting exposes grain filling to March heat and elevates downside yield-failure risk."
                )
            else:
                advisory_lines.append(
                    f"Sowing on {sow_cal} sits inside the low-risk early/optimal window (Nov 1 to Nov 20), protecting grain weight."
                )

            if is_over_n:
                advisory_lines.append(
                    f"Nitrogen dose ({nitrogen} kg/ha) exceeds the diminishing-returns threshold (~155 kg/ha). Trimming toward 135 kg/ha preserves yield while cutting cash outlay."
                )
            elif nitrogen < 105:
                advisory_lines.append(
                    f"Nitrogen dose ({nitrogen} kg/ha) is below the balanced irrigated target (135 kg/ha), leaving achievable grain margin unrealized."
                )
            else:
                advisory_lines.append(
                    f"Fertiliser balance (N={nitrogen}, P={phosphorus} kg/ha) aligns with the cost-effective plateau identified by the GAM spline."
                )

            if is_hot:
                advisory_lines.append(
                    f"March heat outlook ({march_temp:.1f} C) crosses the 32 C stress inflection. Recommend heat-tolerant varieties (Akbar-2019, Dilkhush-2021) and timely milking-stage irrigation."
                )

            banner_cls = "verdict-banner warn" if (is_late or is_hot or sim["risk_below_3200"] >= 15.0) else "verdict-banner"
            st.markdown(
                f'<div class="{banner_cls}">' + "<br/><br/>".join(advisory_lines) + "</div>",
                unsafe_allow_html=True,
            )

            opt_sim = simulate_field_prediction(
                bundle=bundle,
                district=district,
                soil_type=soil_type,
                sowing_offset=12,
                nitrogen=135.0,
                phosphorus=65.0,
                march_temp=float(march_temp),
                rainfall=float(rainfall),
                irrigations=int(irrigations),
                n_draws=1000,
            )
            delta_y = sim["mean_kg"] - opt_sim["mean_kg"]
            delta_m = sim["net_margin_pkr"] - opt_sim["net_margin_pkr"]
            st.markdown(
                f"""
                <div class="panel-box" style="margin-top: 10px;">
                    <div class="panel-heading">Delta vs Primary Advisory (Nov 12, N135 / P65)</div>
                    <div style="font-family: 'IBM Plex Mono', monospace; font-size: 12.2px; line-height: 1.65;">
                        Yield Difference: <b>{delta_y:+.0f} kg/ha</b><br/>
                        Net Margin Difference: <b>PKR {delta_m:+,.0f} / ha</b><br/>
                        Risk Shift: <b>{sim['risk_below_3200'] - opt_sim['risk_below_3200']:+.1f} percentage points</b>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # =========================================================================
    # SECTION 2: 2026-27 MULTAN FORECASTS & RISK MATRIX
    # =========================================================================
    elif active_section == "2026-27 Forecasts":
        st.markdown('<div class="panel-heading">District-Wise 2026-27 Yield Forecasts &amp; 95% Prediction Intervals</div>', unsafe_allow_html=True)
        scen_choice = st.selectbox(
            "Filter Weather Scenario",
            ["All Scenarios"] + sorted(data["forecast"]["scenario"].unique().tolist()),
        )
        fc_view = data["forecast"] if scen_choice == "All Scenarios" else data["forecast"][data["forecast"]["scenario"] == scen_choice]
        st.dataframe(fc_view, use_container_width=True, hide_index=True)

        fig7 = FIGURES_DIR / "07_multan_2026_27_forecast_intervals.png"
        if not fig7.exists():
            fig7 = FIGURES_DIR / "07_multan_2024_25_forecast_intervals.png"
        if fig7.exists():
            st.image(str(fig7), caption="Figure 7: Multan Division 2026-27 Forecast Intervals and Sowing x Fertiliser Risk-Return Frontier.", use_container_width=True)

        st.markdown('<div class="panel-heading">Sowing Window x Fertiliser Strategy Risk-Rule Matrix</div>', unsafe_allow_html=True)
        st.dataframe(data["rules"], use_container_width=True, hide_index=True)

    # =========================================================================
    # SECTION 3: MODEL BENCHMARKS & STATISTICAL DIAGNOSTICS
    # =========================================================================
    elif active_section == "Model Benchmarks":
        st.markdown('<div class="panel-heading">Competing Model Selection: Pooled OLS vs REML LMM vs Penalized B-Spline GAM</div>', unsafe_allow_html=True)
        st.dataframe(data["comp"], use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2, gap="medium")
        fig4 = FIGURES_DIR / "04_gam_partial_dependence_curves.png"
        fig5 = FIGURES_DIR / "05_model_diagnostics_4panel.png"
        if fig4.exists():
            c1.image(str(fig4), caption="Figure 4: GAM Non-Linear Partial Response Curves (Nitrogen, Phosphorus, Sowing, March Heat).", use_container_width=True)
        if fig5.exists():
            c2.image(str(fig5), caption="Figure 5: Residual Diagnostics, Normal Q-Q, Scale-Location, and Cook's Distance.", use_container_width=True)

        st.markdown('<div class="panel-heading">Multicollinearity (VIF), Normality &amp; Influence Audit</div>', unsafe_allow_html=True)
        st.dataframe(data["diag"], use_container_width=True, hide_index=True)

        fig6 = FIGURES_DIR / "06_random_effects_blups.png"
        if fig6.exists():
            st.image(str(fig6), caption="Figure 6: Hierarchical LMM District Random-Intercept BLUPs.", use_container_width=True)

    # =========================================================================
    # SECTION 4: DATA RECONCILIATION AUDIT & BILINGUAL BRIEFINGS
    # =========================================================================
    else:
        st.markdown('<div class="panel-heading">Official CRS Punjab Trends &amp; Spatial Heterogeneity</div>', unsafe_allow_html=True)
        a1, a2 = st.columns(2, gap="medium")
        fig1 = FIGURES_DIR / "01_yield_trends_multan_vs_punjab.png"
        fig2 = FIGURES_DIR / "02_district_variability_boxplot.png"
        if fig1.exists():
            a1.image(str(fig1), caption="Figure 1: 9-Season Official CRS Yield Trends (Multan Division vs Punjab).", use_container_width=True)
        if fig2.exists():
            a2.image(str(fig2), caption="Figure 2: District Yield Variability Justifying Random Effects.", use_container_width=True)

        st.markdown('<div class="panel-heading">Data Cleaning &amp; Cross-Source Reconciliation Log</div>', unsafe_allow_html=True)
        st.dataframe(data["log"], use_container_width=True, hide_index=True)

        st.markdown('<div class="panel-heading">Observational Study Design Critique &amp; Causal Limits</div>', unsafe_allow_html=True)
        st.dataframe(data["audit"], use_container_width=True, hide_index=True)

        st.markdown('<div class="panel-heading">Download Stakeholder Extension Briefs</div>', unsafe_allow_html=True)
        d1, d2 = st.columns(2)
        html_brief = REPORTS_DIR / "advisory_brief_en_ur.html"
        pdf_brief = REPORTS_DIR / "advisory_brief_executive_en.pdf"
        if html_brief.exists():
            d1.download_button(
                "Download Bilingual English + Urdu Brief (HTML)",
                data=html_brief.read_bytes(),
                file_name="advisory_brief_en_ur.html",
                mime="text/html",
            )
        if pdf_brief.exists():
            d2.download_button(
                "Download Executive Summary Brief (PDF)",
                data=pdf_brief.read_bytes(),
                file_name="advisory_brief_executive_en.pdf",
                mime="application/pdf",
            )

    # =========================================================================
    # GOVERNANCE FOOTER: TERMS OF SERVICE & PRIVACY POLICY
    # =========================================================================
    st.markdown('<div class="footer-legal">', unsafe_allow_html=True)
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        with st.expander("Terms of Service & Agronomic Advisory Disclaimer"):
            st.write(
                "This decision-support application is provided for agricultural extension planning, "
                "statistical education, and risk-management guidance across Multan Division. District yield "
                "baselines come from official Crop Reporting Service (CRS) Punjab publications (2015-16 to 2023-24). "
                "Farm-level fertiliser, sowing, and weather response curves reflect observational and calibrated "
                "estimates rather than randomized field trials. Extension officers and farmers should combine these "
                "forecasts with local soil testing, canal schedules, and Directorate of Agriculture advisories before "
                "making binding input purchases."
            )
    with f_col2:
        with st.expander("Privacy Policy & Data Governance"):
            st.write(
                "This dashboard runs locally or on Streamlit Community Cloud and does not transmit farmer PII "
                "to third-party databases. All processed tables use anonymized synthetic farm identifiers "
                "anchored strictly to public aggregate district statistics published by CRS Punjab and FAOSTAT. "
                "No farmer names, phone numbers, or parcel coordinates are collected, stored, or shared."
            )
    st.markdown(
        "Punjab Wheat Yield Statistical Decision-Support Pipeline | Official CRS Punjab 2015-2024 | Metric Standard: 1 Maund = 40 kg"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()