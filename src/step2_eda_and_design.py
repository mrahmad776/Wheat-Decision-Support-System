"""
Step 2B: Exploratory Data Analysis (EDA) & Observational Study Design Critique
------------------------------------------------------------------------------
Generates publication-ready EDA summary tables, an automated observational
design critique audit (unbalancedness, ICC, confounding, selection bias,
causal limits), and 3 high-resolution (300 DPI) analytical figures justifying
Hierarchical Mixed Modeling (LMM) vs Non-Linear GAM.

Outputs:
    - outputs/tables/eda_summary_stats.csv
    - outputs/tables/experimental_design_audit.csv
    - outputs/figures/01_yield_trends_multan_vs_punjab.png
    - outputs/figures/02_district_variability_boxplot.png
    - outputs/figures/03_nonlinear_fertiliser_sowing_eda.png
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    FIGURES_DIR,
    LOGS_DIR,
    MULTAN_DIVISION_DISTRICTS,
    PROCESSED_DIR,
    SEASONS_ORDERED,
    TABLES_DIR,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "pipeline_execution.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

# Clean, publication-ready Matplotlib/Seaborn styling
sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
    }
)


def _compute_icc_oneway(df: pd.DataFrame, group_col: str, target_col: str) -> float:
    """Compute one-way random-effects Intraclass Correlation Coefficient (ICC(1))."""
    groups = [g[target_col].to_numpy() for _, g in df.groupby(group_col) if len(g) >= 2]
    k = len(groups)
    n_total = sum(len(g) for g in groups)
    if k < 2 or n_total <= k:
        return 0.0
    grand_mean = np.mean(np.concatenate(groups))
    ss_between = sum(len(g) * (np.mean(g) - grand_mean) ** 2 for g in groups)
    ss_within = sum(np.sum((g - np.mean(g)) ** 2) for g in groups)
    ms_between = ss_between / (k - 1)
    ms_within = ss_within / (n_total - k)
    n_sizes = np.array([len(g) for g in groups], dtype=float)
    n0 = (n_total - np.sum(n_sizes ** 2) / n_total) / (k - 1)
    icc = (ms_between - ms_within) / (ms_between + (n0 - 1.0) * ms_within)
    return float(np.clip(icc, 0.0, 1.0))


def _build_eda_summary_table(farm_df: pd.DataFrame) -> pd.DataFrame:
    """Compute comprehensive descriptive & distributional statistics across key strata."""
    key_vars = [
        "yield_kg_ha",
        "nitrogen_kg_ha",
        "phosphorus_kg_ha",
        "sowing_days_after_nov1",
        "march_max_temp_c",
        "seasonal_rainfall_mm",
        "irrigation_count",
        "fertiliser_cost_pkr_ha",
        "net_margin_over_fert_pkr_ha",
    ]
    key_vars = [v for v in key_vars if v in farm_df.columns]

    rows: list[dict] = []
    strata = [
        ("All Punjab (Master Panel)", farm_df),
        ("Multan Division (4 Focus Districts)", farm_df[farm_df["is_multan_division"] == 1]),
        ("Rest of Punjab (37 Districts)", farm_df[farm_df["is_multan_division"] == 0]),
    ]
    for stratum_name, sub in strata:
        for var in key_vars:
            s = sub[var].dropna()
            sw_sample = s.sample(min(len(s), 4500), random_state=42)
            _, sw_p = stats.shapiro(sw_sample)
            rows.append(
                {
                    "stratum": stratum_name,
                    "variable": var,
                    "n": int(len(s)),
                    "mean": round(float(s.mean()), 2),
                    "sd": round(float(s.std(ddof=1)), 2),
                    "median": round(float(s.median()), 2),
                    "iqr": round(float(s.quantile(0.75) - s.quantile(0.25)), 2),
                    "min": round(float(s.min()), 2),
                    "max": round(float(s.max()), 2),
                    "skewness": round(float(stats.skew(s)), 3),
                    "kurtosis_excess": round(float(stats.kurtosis(s)), 3),
                    "shapiro_p": round(float(sw_p), 5),
                }
            )

    summary_df = pd.DataFrame(rows)
    out_path = TABLES_DIR / "eda_summary_stats.csv"
    summary_df.to_csv(out_path, index=False)
    logger.info("Saved EDA summary statistics -> %s (rows=%d)", out_path, len(summary_df))
    return summary_df


def _build_design_critique_audit(crs_df: pd.DataFrame, farm_df: pd.DataFrame) -> pd.DataFrame:
    """Quantify observational study design limits, panel imbalance, clustering & confounding."""
    dist_crs = crs_df[crs_df["entity_type"] == "district"]
    seasons_per_farm = farm_df.groupby("farm_id")["season"].nunique()
    seasons_per_dist = dist_crs.groupby("district")["season"].nunique()

    icc_district = _compute_icc_oneway(farm_df, "district", "yield_kg_ha")
    icc_farm = _compute_icc_oneway(farm_df, "farm_id", "yield_kg_ha")

    r_n_irri, p_n_irri = stats.pearsonr(farm_df["nitrogen_kg_ha"], farm_df["irrigation_count"])
    r_n_p, _ = stats.pearsonr(farm_df["nitrogen_kg_ha"], farm_df["phosphorus_kg_ha"])
    r_sow_n, _ = stats.pearsonr(farm_df["sowing_days_after_nov1"], farm_df["nitrogen_kg_ha"])

    ds_check = farm_df.groupby(["district", "season"]).agg(
        farm_mean=("yield_kg_ha", "mean"),
        crs_official=("official_district_yield_kg_ha", "first"),
    ).dropna()
    r_align = float(ds_check["farm_mean"].corr(ds_check["crs_official"]))
    mae_align = float((ds_check["farm_mean"] - ds_check["crs_official"]).abs().mean())

    imputed_pct = float(farm_df.get("any_feature_imputed", pd.Series(0)).mean() * 100.0)
    multan_share = float(farm_df["is_multan_division"].mean() * 100.0)

    audit_rows = [
        {
            "design_dimension": "Study Type & Causal Scope",
            "metric_value": "Observational Multi-Year Panel (Non-Randomized)",
            "statistical_implication": (
                "Fertiliser doses and sowing dates are chosen by farmers rather than randomly assigned; "
                "model coefficients estimate conditional associations, not pure randomized causal ATEs."
            ),
            "modeling_mitigation": (
                "Control for agro-climatic confounders (irrigation, soil, March heat, rainfall) + district/farm random effects."
            ),
        },
        {
            "design_dimension": "Panel Unbalancedness (Administrative & Survey Attrition)",
            "metric_value": (
                f"Districts: {int((seasons_per_dist == 9).sum())} with 9 yrs, {int((seasons_per_dist < 9).sum())} split districts (2 yrs); "
                f"Farms: median {seasons_per_farm.median():.0f} seasons (range {seasons_per_farm.min()}-{seasons_per_farm.max()})"
            ),
            "statistical_implication": (
                "Standard repeated-measures ANOVA fails on unbalanced panels and drops split districts or partially observed farms."
            ),
            "modeling_mitigation": (
                "Use REML Linear Mixed-Effects Models (LMM) and penalized GAMs that natively handle unbalanced longitudinal data."
            ),
        },
        {
            "design_dimension": "Hierarchical Clustering (Intraclass Correlation)",
            "metric_value": f"ICC(District) = {icc_district:.3f} | ICC(Farm) = {icc_farm:.3f}",
            "statistical_implication": (
                f"{icc_district * 100:.1f}% of yield variance sits between districts and {icc_farm * 100:.1f}% between farms; "
                "naive OLS violates independence and underestimates standard errors."
            ),
            "modeling_mitigation": (
                "Include random intercepts for District/Farm in LMM and district fixed/smooth terms in GAM; evaluate with grouped CV."
            ),
        },
        {
            "design_dimension": "Confounding & Input Collinearity (Selection Bias)",
            "metric_value": (
                f"r(N, Irrigation)={r_n_irri:+.3f} (p={p_n_irri:.1e}) | "
                f"r(N, P)={r_n_p:+.3f} | r(Sowing, N)={r_sow_n:+.3f}"
            ),
            "statistical_implication": (
                "Irrigated and better-resourced farms apply more N & P and sow closer to optimal windows; "
                "unadjusted bivariate summaries overstate fertiliser returns."
            ),
            "modeling_mitigation": (
                "Verify multicollinearity via VIF (<5 threshold) in Step 3B and report adjusted partial effects / GAM curves."
            ),
        },
        {
            "design_dimension": "Stratified Sampling Density (Multan Focus)",
            "metric_value": f"Multan Division = {multan_share:.1f}% of farm rows (4 of 41 districts)",
            "statistical_implication": (
                "Oversampling Multan Division sharpens local forecast precision for extension officers, "
                "while remaining 37 Punjab districts supply cross-climatic temperature/rainfall variation."
            ),
            "modeling_mitigation": (
                "Report province-wide validation alongside dedicated Multan Division subgroup RMSE and 95% Prediction Intervals."
            ),
        },
        {
            "design_dimension": "Missingness & Layer-2 Calibration Transparency",
            "metric_value": (
                f"Imputed rows={imputed_pct:.1f}% | CRS Official Alignment r={r_align:.4f} (MAE={mae_align:.1f} kg/ha)"
            ),
            "statistical_implication": (
                "Layer 1 yields are 100% official CRS Punjab records; Layer 2 farm covariates are agronomically calibrated "
                "around official district yields because CRS does not publish farm-level fertiliser or sowing logs."
            ),
            "modeling_mitigation": (
                "Flagged imputed records with indicator columns and documented two-layer architecture transparently for stakeholders."
            ),
        },
    ]

    audit_df = pd.DataFrame(audit_rows)
    out_path = TABLES_DIR / "experimental_design_audit.csv"
    audit_df.to_csv(out_path, index=False)
    logger.info(
        "Saved Experimental Design Audit -> %s | ICC(district)=%.3f, ICC(farm)=%.3f, CRS alignment r=%.4f",
        out_path, icc_district, icc_farm, r_align,
    )
    return audit_df


def _plot_01_yield_trends(crs_df: pd.DataFrame) -> None:
    """Figure 1: Official 9-Season Wheat Yield Trends (Multan Division vs Punjab)."""
    prov = crs_df[crs_df["entity_type"] == "province"].set_index("season").reindex(SEASONS_ORDERED)
    dist = crs_df[crs_df["entity_type"] == "district"]
    multan_piv = (
        dist[dist["district"].isin(MULTAN_DIVISION_DISTRICTS)]
        .pivot(index="season", columns="district", values="yield_kg_ha_total")
        .reindex(SEASONS_ORDERED)
    )

    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    x = np.arange(len(SEASONS_ORDERED))

    ax.plot(
        x, prov["yield_kg_ha_total"],
        color="#1f2937", linestyle="--", linewidth=2.6, marker="s", markersize=6,
        label="Punjab Official Average", zorder=5,
    )

    palette = {"Multan": "#d97706", "Lodhran": "#059669", "Khanewal": "#2563eb", "Vehari": "#7c3aed"}
    for dname in MULTAN_DIVISION_DISTRICTS:
        ax.plot(
            x, multan_piv[dname],
            color=palette[dname], linewidth=2.2, marker="o", markersize=6,
            label=f"{dname} District", alpha=0.92,
        )

    idx_2122 = SEASONS_ORDERED.index("2021-22")
    idx_2324 = SEASONS_ORDERED.index("2023-24")
    ax.axvspan(idx_2122 - 0.3, idx_2122 + 0.3, color="#fecaca", alpha=0.35, zorder=1)
    ax.annotate(
        "March 2022 Heatwave\n(Punjab dip to 3,053 kg/ha;\nIrrigated South buffered)",
        xy=(idx_2122, prov.loc["2021-22", "yield_kg_ha_total"]),
        xytext=(idx_2122 - 2.3, 2760),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff1f2", edgecolor="#ef4444", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.2),
    )

    ax.annotate(
        "2023-24 Record Yield\nVehari: 4,022 | Multan: 3,941 kg/ha",
        xy=(idx_2324, multan_piv.loc["2023-24", "Vehari"]),
        xytext=(idx_2324 - 2.75, 4120),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#059669", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.2),
    )

    ax.set_title("Official Punjab Wheat Yield Trends (2015-16 to 2023-24): Multan Division vs Provincial Average", pad=14)
    ax.set_xlabel("Rabi Wheat Season")
    ax.set_ylabel("Official Average Yield (kg / hectare)")
    ax.set_xticks(x)
    ax.set_xticklabels(SEASONS_ORDERED, rotation=20)
    ax.set_ylim(2650, 4280)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95, ncol=2)
    ax.grid(True, linestyle=":", alpha=0.6)

    fig.tight_layout()
    out_fig = FIGURES_DIR / "01_yield_trends_multan_vs_punjab.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Figure 1 -> %s", out_fig)


def _plot_02_district_boxplot(crs_df: pd.DataFrame) -> None:
    """Figure 2: Across-District Yield Variability Boxplot (Justifying Random Effects)."""
    dist_df = crs_df[crs_df["entity_type"] == "district"].copy()
    med_order = dist_df.groupby("district")["yield_kg_ha_total"].median().sort_values(ascending=False)
    selected = list(dict.fromkeys(
        list(med_order.head(10).index) + MULTAN_DIVISION_DISTRICTS + list(med_order.tail(8).index)
    ))
    sub = dist_df[dist_df["district"].isin(selected)].copy()
    ordered_names = (
        sub.groupby("district")["yield_kg_ha_total"].median().sort_values(ascending=True).index.tolist()
    )

    fig, ax = plt.subplots(figsize=(11.0, 8.2))
    box_colors = [
        "#f59e0b" if d in MULTAN_DIVISION_DISTRICTS else ("#93c5fd" if med_order[d] >= 2800 else "#fca5a5")
        for d in ordered_names
    ]
    data_list = [sub.loc[sub["district"] == d, "yield_kg_ha_total"].to_numpy() for d in ordered_names]
    bp = ax.boxplot(data_list, vert=False, patch_artist=True, widths=0.65, showfliers=True)

    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("#374151")
    for med in bp["medians"]:
        med.set_color("#111827")
        med.set_linewidth(1.8)

    punjab_med = float(dist_df["yield_kg_ha_total"].median())
    ax.axvline(punjab_med, color="#1f2937", linestyle="--", linewidth=1.6, label=f"All-District Median ({punjab_med:,.0f} kg/ha)")

    legend_handles = [
        Patch(facecolor="#f59e0b", edgecolor="#374151", label="Multan Division Focus Districts"),
        Patch(facecolor="#93c5fd", edgecolor="#374151", label="Irrigated Plains (High-Yield Tier)"),
        Patch(facecolor="#fca5a5", edgecolor="#374151", label="Barani / Rainfed & Arid Tier"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="white")

    ax.set_yticks(np.arange(1, len(ordered_names) + 1))
    ax.set_yticklabels(ordered_names, fontsize=9.5)
    ax.set_xlabel("Official District Wheat Yield (kg / hectare, 2015-16 to 2023-24)")
    ax.set_title("Strong Spatial Heterogeneity Across Punjab Districts (Justifying Hierarchical Random Effects)", pad=12)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)

    fig.tight_layout()
    out_fig = FIGURES_DIR / "02_district_variability_boxplot.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Figure 2 -> %s", out_fig)


def _plot_03_nonlinear_eda(farm_df: pd.DataFrame) -> None:
    """Figure 3: 3-Panel Non-Linear Covariate Relationships (Justifying GAM vs Linear LMM)."""
    irri = farm_df[farm_df["irrigation_count"] >= 2].copy()

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True)
    panels = [
        ("nitrogen_kg_ha", "Applied Nitrogen (kg / ha)", "A. Diminishing Nitrogen Returns", "#2563eb"),
        ("sowing_days_after_nov1", "Sowing Delay (Days After Nov 1)", "B. Non-Linear Late Sowing Penalty", "#d97706"),
        ("march_max_temp_c", "March Mean Max Temp (°C)", "C. Terminal March Heat Stress", "#dc2626"),
    ]

    for ax, (col, xlabel, title, color) in zip(axes, panels):
        x = irri[col].to_numpy()
        y = irri["yield_kg_ha"].to_numpy()
        ax.scatter(x, y, s=14, alpha=0.22, color=color, edgecolors="none")

        sm = lowess(y, x, frac=0.35, return_sorted=True)
        ax.plot(sm[:, 0], sm[:, 1], color="#111827", linewidth=2.6, label="LOWESS Smooth")

        slope, intercept = np.polyfit(x, y, 1)
        x_grid = np.linspace(x.min(), x.max(), 100)
        ax.plot(x_grid, slope * x_grid + intercept, color="#6b7280", linestyle="--", linewidth=1.6, label="Linear Fit")

        if col == "sowing_days_after_nov1":
            ax.axvspan(0, 20, color="#bbf7d0", alpha=0.30, label="Optimal Window (Nov 1-20)")
        elif col == "march_max_temp_c":
            ax.axvline(32.0, color="#991b1b", linestyle=":", linewidth=1.6, label="Heat Threshold (~32°C)")
        elif col == "nitrogen_kg_ha":
            ax.axvspan(125, 160, color="#dbeafe", alpha=0.45, label="Economic Zone (125-160)")

        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel)
        ax.legend(loc="lower left", fontsize=8.3, frameon=True, facecolor="white", framealpha=0.9)
        ax.grid(True, linestyle=":", alpha=0.5)

    axes[0].set_ylabel("Farm Wheat Yield (kg / hectare)")
    fig.suptitle(
        "Non-Linear Yield Response Patterns in Irrigated Punjab Farms (Visual Motivation for GAM vs Linear LMM)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_fig = FIGURES_DIR / "03_nonlinear_fertiliser_sowing_eda.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Figure 3 -> %s", out_fig)


def run_eda_and_design_audit() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute Step 2B EDA tables, observational design critique, and figures."""
    logger.info("=== STEP 2B: Exploratory Data Analysis & Observational Design Audit ===")
    crs_path = PROCESSED_DIR / "punjab_wheat_official_2015_2024.csv"
    farm_path = PROCESSED_DIR / "farm_panel_clean_master.csv"

    if not crs_path.exists() or not farm_path.exists():
        raise FileNotFoundError("Processed datasets missing! Run Step 1A, 1B, and 2A first.")

    crs_df = pd.read_csv(crs_path)
    farm_df = pd.read_csv(farm_path)

    summary_df = _build_eda_summary_table(farm_df)
    audit_df = _build_design_critique_audit(crs_df, farm_df)

    _plot_01_yield_trends(crs_df)
    _plot_02_district_boxplot(crs_df)
    _plot_03_nonlinear_eda(farm_df)

    logger.info("Step 2B completed successfully.")
    return summary_df, audit_df


if __name__ == "__main__":
    run_eda_and_design_audit()