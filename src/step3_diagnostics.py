"""
Step 3B: Statistical Diagnostics, Multicollinearity (VIF), Influence & GAM Curves
-------------------------------------------------------------------------------
Runs rigorous diagnostic checks on the competing models (OLS, LMM, GAM):
  - Multicollinearity audit (Variance Inflation Factor — VIF)
  - Residual normality (Shapiro-Wilk, Skewness, Excess Kurtosis)
  - Homoscedasticity check (Breusch-Pagan LM test)
  - Influential observations audit (Cook's Distance > 4/n)
  - Visuals (300 DPI):
      * Figure 4: GAM Non-Linear Partial Dependence Curves (N, P, Sowing, Heat)
      * Figure 5: 4-Panel Model Diagnostics (Residuals vs Fitted, Q-Q, Scale-Location, Cook's D)
      * Figure 6: District Random-Effects BLUPs Caterpillar Plot (LMM)

Outputs:
    - outputs/tables/diagnostics_vif_normality.csv
    - outputs/figures/04_gam_partial_dependence_curves.png
    - outputs/figures/05_model_diagnostics_4panel.png
    - outputs/figures/06_random_effects_blups.png
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import OLSInfluence, variance_inflation_factor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from config.settings import FIGURES_DIR, LOGS_DIR, MULTAN_DIVISION_DISTRICTS, TABLES_DIR

MODELS_DIR = getattr(settings, "MODELS_DIR", settings.OUTPUT_DIR / "models")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "pipeline_execution.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.03)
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


def _compute_vif_and_residual_diagnostics(pred_df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Calculate VIF for continuous predictors, Cook's D, Shapiro-Wilk, and Breusch-Pagan."""
    num_cols = [
        "nitrogen_kg_ha",
        "phosphorus_kg_ha",
        "sowing_days_after_nov1",
        "march_max_temp_c",
        "seasonal_rainfall_mm",
        "irrigation_count",
        "season_start_year",
    ]
    X_num = sm.add_constant(pred_df[num_cols].astype(float))
    diag_rows: list[dict] = []

    for i, col in enumerate(num_cols, start=1):
        vif_val = float(variance_inflation_factor(X_num.values, i))
        status = "PASS (<5)" if vif_val < 5.0 else ("MODERATE (5-10)" if vif_val < 10.0 else "HIGH (>10)")
        diag_rows.append(
            {
                "check_group": "Multicollinearity (VIF)",
                "metric_or_feature": col,
                "statistic": round(vif_val, 3),
                "p_value": np.nan,
                "status": status,
            }
        )

    for model_tag, r_col in [("OLS", "resid_ols"), ("LMM", "resid_lmm"), ("GAM", "resid_gam")]:
        resid = pred_df[r_col].to_numpy(dtype=float)
        sw_stat, sw_p = stats.shapiro(pd.Series(resid).sample(min(len(resid), 4500), random_state=42))
        _, bp_p, _, _ = het_breuschpagan(resid, X_num)
        skew_v = float(stats.skew(resid))
        kurt_v = float(stats.kurtosis(resid))

        diag_rows.append(
            {
                "check_group": f"Residual Normality ({model_tag})",
                "metric_or_feature": "Shapiro-Wilk W (Skew / Excess Kurt)",
                "statistic": round(float(sw_stat), 4),
                "p_value": round(float(sw_p), 5),
                "status": f"Skew={skew_v:+.2f}, Kurt={kurt_v:+.2f} | " + ("Near-Normal" if abs(skew_v) < 0.5 else "Skewed"),
            }
        )
        diag_rows.append(
            {
                "check_group": f"Homoscedasticity ({model_tag})",
                "metric_or_feature": "Breusch-Pagan LM p-value",
                "statistic": round(float(np.std(resid, ddof=1)), 2),
                "p_value": round(float(bp_p), 5),
                "status": "Homoscedastic" if bp_p >= 0.05 else "Mild Heteroscedasticity (use robust/bootstrap PI)",
            }
        )

    aux_ols = sm.OLS(pred_df["yield_kg_ha"].astype(float), X_num).fit()
    cooks_d = np.asarray(OLSInfluence(aux_ols).cooks_distance[0], dtype=float)
    thresh = 4.0 / len(pred_df)
    n_infl = int((cooks_d > thresh).sum())
    diag_rows.append(
        {
            "check_group": "Influence Audit",
            "metric_or_feature": f"Cook's Distance > 4/n ({thresh:.4f})",
            "statistic": round(float(np.max(cooks_d)), 4),
            "p_value": np.nan,
            "status": f"{n_infl} rows ({n_infl / len(pred_df) * 100:.2f}%), max D={np.max(cooks_d):.4f} (<0.5 safe)",
        }
    )

    diag_df = pd.DataFrame(diag_rows)
    out_path = TABLES_DIR / "diagnostics_vif_normality.csv"
    diag_df.to_csv(out_path, index=False)
    logger.info("Saved Diagnostics Table -> %s (rows=%d)", out_path, len(diag_df))
    return diag_df, cooks_d


def _plot_04_gam_partial_curves(pred_df: pd.DataFrame, bundle: dict) -> None:
    """Figure 4: 4-Panel GAM Partial Effect Curves (Multan Baseline Reference)."""
    gam_bundle = bundle["gam_bundle"]
    gam_res = gam_bundle["result"]
    lin_cols = gam_bundle["lin_columns"]
    smooth_cols = bundle["smooth_cols"]
    bounds = gam_bundle["smooth_bounds"]

    ref_row = pd.DataFrame(
        [
            {
                "district": "Multan",
                "soil_type": "Loam",
                "irrigation_count": 4.0,
                "time_idx": 8.0,
                "nitrogen_kg_ha": 135.0,
                "phosphorus_kg_ha": 70.0,
                "sowing_days_after_nov1": 12.0,
                "march_max_temp_c": 31.8,
                "seasonal_rainfall_mm": 45.0,
            }
        ]
    )

    def _build_lin(df_in: pd.DataFrame) -> pd.DataFrame:
        lin = pd.DataFrame(index=df_in.index)
        lin["const"] = 1.0
        lin["irrigation_count"] = df_in["irrigation_count"].astype(float)
        lin["time_idx"] = df_in["time_idx"].astype(float)
        soil_d = pd.get_dummies(df_in["soil_type"], prefix="soil", dtype=float)
        dist_d = pd.get_dummies(df_in["district"], prefix="dist", dtype=float)
        lin = pd.concat([lin, soil_d, dist_d], axis=1)
        return lin.reindex(columns=lin_cols, fill_value=0.0)

    panels = [
        ("nitrogen_kg_ha", "Applied Nitrogen (kg/ha)", "A. Nitrogen Response (Diminishing Returns)", (40, 220), "#2563eb"),
        ("phosphorus_kg_ha", "Applied Phosphorus (kg/ha)", "B. Phosphorus Response Curve", (20, 120), "#059669"),
        ("sowing_days_after_nov1", "Sowing Offset (Days After Nov 1)", "C. Sowing Date Cliff (Post-Nov 20 Drop)", (-5, 45), "#d97706"),
        ("march_max_temp_c", "March Mean Max Temperature (°C)", "D. March Terminal Heat Stress Curve", (25, 37.5), "#dc2626"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    axes = axes.ravel()

    for ax, (col, xlabel, title, (xmin, xmax), color) in zip(axes, panels):
        lo_b, hi_b = bounds[col]
        grid_vals = np.linspace(max(xmin, lo_b), min(xmax, hi_b), 80)
        grid_df = pd.concat([ref_row] * len(grid_vals), ignore_index=True)
        grid_df[col] = grid_vals

        exog_lin = _build_lin(grid_df)
        x_sm = grid_df[smooth_cols].astype(float)
        sf = gam_res.get_prediction(exog=exog_lin, exog_smooth=x_sm).summary_frame(alpha=0.05)

        mean_y = sf["mean"].to_numpy()
        ci_lo = sf["mean_ci_lower"].to_numpy()
        ci_hi = sf["mean_ci_upper"].to_numpy()

        ax.plot(grid_vals, mean_y, color=color, linewidth=2.6, label="GAM Smooth Estimate")
        ax.fill_between(grid_vals, ci_lo, ci_hi, color=color, alpha=0.18, label="95% Confidence Band")

        if col == "nitrogen_kg_ha":
            ax.axvspan(125, 155, color="#bfdbfe", alpha=0.35, label="Cost-Effective Zone (125-155 kg/ha)")
        elif col == "phosphorus_kg_ha":
            ax.axvspan(60, 80, color="#a7f3d0", alpha=0.35, label="Optimal Zone (60-80 kg/ha)")
        elif col == "sowing_days_after_nov1":
            ax.axvspan(0, 20, color="#bbf7d0", alpha=0.35, label="Optimal Window (Nov 1-20)")
            ax.axvline(20, color="#b45309", linestyle="--", linewidth=1.4)
        elif col == "march_max_temp_c":
            ax.axvline(32.0, color="#991b1b", linestyle="--", linewidth=1.5, label="Heat-Stress Threshold (~32°C)")

        ax.set_title(title, fontsize=11)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Predicted Multan Yield (kg/ha)")
        ax.legend(loc="best", fontsize=8.5, frameon=True, facecolor="white")
        ax.grid(True, linestyle=":", alpha=0.55)

    fig.suptitle(
        "GAM Penalized B-Spline Partial Response Curves (Holding Other Covariates at Multan Irrigated Baseline)",
        fontsize=13, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_fig = FIGURES_DIR / "04_gam_partial_dependence_curves.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Figure 4 -> %s", out_fig)


def _plot_05_diagnostics_4panel(pred_df: pd.DataFrame, cooks_d: np.ndarray) -> None:
    """Figure 5: 4-Panel Diagnostic Check for Winning GAM Model."""
    fitted = pred_df["pred_gam"].to_numpy(dtype=float)
    resid = pred_df["resid_gam"].to_numpy(dtype=float)
    std_resid = (resid - np.mean(resid)) / np.std(resid, ddof=1)

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))

    ax = axes[0, 0]
    ax.scatter(fitted, resid, s=14, alpha=0.35, color="#2563eb", edgecolors="none")
    ax.axhline(0, color="#dc2626", linestyle="--", linewidth=1.6)
    ax.set_title("A. Residuals vs Fitted Values (GAM)")
    ax.set_xlabel("Fitted Yield (kg/ha)")
    ax.set_ylabel("Residual (kg/ha)")

    ax = axes[0, 1]
    (osm, osr), (slope, intercept, _) = stats.probplot(std_resid, dist="norm")
    ax.scatter(osm, osr, s=14, alpha=0.45, color="#059669", edgecolors="none")
    ax.plot(osm, slope * osm + intercept, color="#dc2626", linewidth=1.8, linestyle="--")
    ax.set_title("B. Normal Q-Q Plot (Standardized GAM Residuals)")
    ax.set_xlabel("Theoretical Normal Quantiles")
    ax.set_ylabel("Sample Quantiles")

    ax = axes[1, 0]
    sqrt_abs = np.sqrt(np.abs(std_resid))
    ax.scatter(fitted, sqrt_abs, s=14, alpha=0.35, color="#7c3aed", edgecolors="none")
    z_line = np.poly1d(np.polyfit(fitted, sqrt_abs, 1))
    xf = np.linspace(fitted.min(), fitted.max(), 80)
    ax.plot(xf, z_line(xf), color="#dc2626", linewidth=2.0)
    ax.set_title("C. Scale-Location Plot (Variance Stability)")
    ax.set_xlabel("Fitted Yield (kg/ha)")
    ax.set_ylabel(r"$\sqrt{|\mathrm{Standardized\ Residual}|}$")

    ax = axes[1, 1]
    idx = np.arange(len(cooks_d))
    thresh = 4.0 / len(cooks_d)
    ax.vlines(idx, 0, cooks_d, colors="#d97706", alpha=0.65, linewidth=0.9)
    ax.axhline(thresh, color="#dc2626", linestyle="--", linewidth=1.4, label=f"4/n threshold ({thresh:.4f})")
    ax.set_title("D. Cook's Distance Influence Diagnostic")
    ax.set_xlabel("Observation Index")
    ax.set_ylabel("Cook's Distance")
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    for a in axes.ravel():
        a.grid(True, linestyle=":", alpha=0.55)

    fig.suptitle("Model Assumption & Residual Diagnostics Suite (GAM & Linear Influence Audit)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_fig = FIGURES_DIR / "05_model_diagnostics_4panel.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Figure 5 -> %s", out_fig)


def _plot_06_random_effects_blups(blup_df: pd.DataFrame) -> None:
    """Figure 6: District Random-Intercept BLUPs Caterpillar Plot from LMM."""
    blup_sorted = blup_df.sort_values("random_intercept_blup_kg_ha", ascending=True).reset_index(drop=True)
    keep_names = list(
        dict.fromkeys(
            list(blup_sorted.head(10)["district"])
            + MULTAN_DIVISION_DISTRICTS
            + list(blup_sorted.tail(12)["district"])
        )
    )
    sub = blup_sorted[blup_sorted["district"].isin(keep_names)].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    y_pos = np.arange(len(sub))
    vals = sub["random_intercept_blup_kg_ha"].to_numpy()
    colors = [
        "#d97706" if d in MULTAN_DIVISION_DISTRICTS else ("#059669" if v >= 0 else "#dc2626")
        for d, v in zip(sub["district"], vals)
    ]

    ax.axvline(0.0, color="#1f2937", linestyle="--", linewidth=1.4)
    ax.hlines(y_pos, 0, vals, colors=colors, linewidth=2.2, alpha=0.85)
    ax.scatter(vals, y_pos, color=colors, s=55, zorder=4)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sub["district"], fontsize=9.5)
    ax.set_xlabel("District Random Intercept BLUP (kg / hectare deviation from Punjab conditional mean)")
    ax.set_title("LMM District Random-Effects BLUPs (Highlighting Multan Division in Amber)", pad=12)
    ax.grid(True, axis="x", linestyle=":", alpha=0.6)

    fig.tight_layout()
    out_fig = FIGURES_DIR / "06_random_effects_blups.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Figure 6 -> %s", out_fig)


def run_diagnostics() -> pd.DataFrame:
    """Execute full Step 3B diagnostic suite and generate Figures 4-6."""
    logger.info("=== STEP 3B: Running Statistical Diagnostics & Generating Curves ===")
    pred_path = TABLES_DIR / "model_predictions_and_residuals.csv"
    blup_path = TABLES_DIR / "lmm_district_blups.csv"
    bundle_path = MODELS_DIR / "gam_model_bundle.pkl"

    if not pred_path.exists() or not bundle_path.exists():
        raise FileNotFoundError("Missing Step 3A artifacts! Run src/step3_models_lmm_vs_gam.py first.")

    pred_df = pd.read_csv(pred_path)
    blup_df = pd.read_csv(blup_path)
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    diag_df, cooks_d = _compute_vif_and_residual_diagnostics(pred_df)
    _plot_04_gam_partial_curves(pred_df, bundle)
    _plot_05_diagnostics_4panel(pred_df, cooks_d)
    _plot_06_random_effects_blups(blup_df)

    logger.info("Step 3B completed successfully.")
    return diag_df


if __name__ == "__main__":
    run_diagnostics()