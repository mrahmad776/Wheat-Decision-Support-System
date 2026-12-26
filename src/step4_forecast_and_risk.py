"""
Step 4: Next-Season (2026-27) Forecasts, 95% Prediction Intervals & Risk Advisory
---------------------------------------------------------------------------------
Uses the winning Penalized B-Spline GAM (from Step 3A) + Monte Carlo weather
and residual uncertainty propagation to deliver actionable decision support
for Multan Division extension officers (Multan, Lodhran, Khanewal, Vehari).

Outputs:
    - outputs/tables/multan_forecast_2026_27.csv
    - outputs/tables/fertiliser_sowing_risk_rules.csv
    - outputs/figures/07_multan_2026_27_forecast_intervals.png
"""

from __future__ import annotations

import logging
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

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
    RANDOM_SEED,
    TABLES_DIR,
)

MODELS_DIR = getattr(settings, "MODELS_DIR", settings.OUTPUT_DIR / "models")
NITROGEN_PKR_PER_KG = getattr(settings, "NITROGEN_PKR_PER_KG", 200.0)
PHOSPHORUS_PKR_PER_KG = getattr(settings, "PHOSPHORUS_PKR_PER_KG", 522.0)
WHEAT_SUPPORT_PRICE_PKR_PER_KG = getattr(settings, "WHEAT_SUPPORT_PRICE_PKR_PER_KG", 97.5)

DOWNSIDE_THRESHOLD_KG_HA = 3200.0  # ~32.4 maunds/acre break-even floor for irrigated South Punjab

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


def _predict_gam_with_se(bundle: dict, df_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return GAM point predictions and parameter estimation standard errors."""
    gam_bundle = bundle["gam_bundle"]
    gam_res = gam_bundle["result"]
    lin_cols = gam_bundle["lin_columns"]
    smooth_cols = bundle["smooth_cols"]
    bounds = gam_bundle["smooth_bounds"]

    lin = pd.DataFrame(index=df_in.index)
    lin["const"] = 1.0
    lin["irrigation_count"] = df_in["irrigation_count"].astype(float)
    lin["time_idx"] = df_in["time_idx"].astype(float)
    soil_d = pd.get_dummies(df_in["soil_type"], prefix="soil", dtype=float)
    dist_d = pd.get_dummies(df_in["district"], prefix="dist", dtype=float)
    lin = pd.concat([lin, soil_d, dist_d], axis=1).reindex(columns=lin_cols, fill_value=0.0)

    x_sm = df_in[smooth_cols].astype(float).copy()
    for col, (lo, hi) in bounds.items():
        x_sm[col] = x_sm[col].clip(lo, hi)

    pred_obj = gam_res.get_prediction(exog=lin, exog_smooth=x_sm)
    sf = pred_obj.summary_frame(alpha=0.05)
    return sf["mean"].to_numpy(dtype=float), sf["mean_se"].to_numpy(dtype=float)


def _generate_multan_forecasts(master_df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Forecast Rabi 2026-27 yield & 95% Prediction Intervals for Multan Division."""
    rng = np.random.default_rng(RANDOM_SEED)
    sigma_pred_base = float(np.sqrt(max(bundle.get("gam_resid_sd", 265.0), bundle.get("gam_cv_rmse", 282.0))**2 + 2 * (55.0**2)))

    recent_m = master_df[
        (master_df["district"].isin(MULTAN_DIVISION_DISTRICTS))
        & (master_df["season_start_year"] >= 2021)
    ]

    scenarios = [
        ("Normal Spring (Baseline)", 0.0, 1.00),
        ("Heatwave Stress (+2.5°C March)", +2.5, 0.75),
        ("Cool Favorable Spring (-1.2°C)", -1.2, 1.15),
    ]

    forecast_rows: list[dict] = []
    n_mc = 3000
    kg_to_mds = MAUND_METRIC_KG * ACRES_PER_HECTARE

    for dist in MULTAN_DIVISION_DISTRICTS:
        d_sub = recent_m[recent_m["district"] == dist]
        base_n = float(d_sub["nitrogen_kg_ha"].median())
        base_p = float(d_sub["phosphorus_kg_ha"].median())
        base_sow = float(d_sub["sowing_days_after_nov1"].median())
        base_irri = float(d_sub["irrigation_count"].median())
        base_temp = float(master_df.loc[master_df["district"] == dist, "march_max_temp_c"].median())
        base_rain = float(master_df.loc[master_df["district"] == dist, "seasonal_rainfall_mm"].median())
        modal_soil = str(d_sub["soil_type"].mode().iloc[0])

        for scen_name, d_temp, rain_mult in scenarios:
            mc_df = pd.DataFrame(
                {
                    "district": [dist] * n_mc,
                    "soil_type": [modal_soil] * n_mc,
                    "irrigation_count": np.clip(np.round(rng.normal(base_irri, 0.4, n_mc)), 3, 5),
                    "time_idx": np.full(n_mc, 9.35),  # Damped 3-step horizon (2023-24 -> 2026-27, phi=0.65)
                    "nitrogen_kg_ha": np.clip(rng.normal(base_n, 10.0, n_mc), 80, 210),
                    "phosphorus_kg_ha": np.clip(rng.normal(base_p, 6.0, n_mc), 35, 110),
                    "sowing_days_after_nov1": np.clip(rng.normal(base_sow, 4.0, n_mc), 0, 35),
                    "march_max_temp_c": np.clip(rng.normal(base_temp + d_temp, 0.65, n_mc), 27.0, 38.0),
                    "seasonal_rainfall_mm": np.clip(rng.normal(base_rain * rain_mult, 8.0, n_mc), 12.0, 120.0),
                }
            )

            mu_hat, se_hat = _predict_gam_with_se(bundle, mc_df)
            total_sd = np.sqrt(se_hat ** 2 + sigma_pred_base ** 2)
            y_sim = np.clip(rng.normal(mu_hat, total_sd), 1500.0, 5800.0)

            mean_kg = float(np.mean(y_sim))
            pi_lo = float(np.percentile(y_sim, 2.5))
            pi_hi = float(np.percentile(y_sim, 97.5))
            p10_kg = float(np.percentile(y_sim, 10.0))
            risk_below_floor = float(np.mean(y_sim < DOWNSIDE_THRESHOLD_KG_HA) * 100.0)

            forecast_rows.append(
                {
                    "forecast_season": "2026-27",
                    "district": dist,
                    "scenario": scen_name,
                    "expected_march_max_c": round(base_temp + d_temp, 1),
                    "expected_yield_kg_ha": round(mean_kg, 1),
                    "pi_95_lower_kg_ha": round(pi_lo, 1),
                    "pi_95_upper_kg_ha": round(pi_hi, 1),
                    "p10_downside_kg_ha": round(p10_kg, 1),
                    "expected_mds_acre": round(mean_kg / kg_to_mds, 2),
                    "pi_95_lower_mds_acre": round(pi_lo / kg_to_mds, 2),
                    "pi_95_upper_mds_acre": round(pi_hi / kg_to_mds, 2),
                    "prob_below_3200_pct": round(risk_below_floor, 1),
                }
            )

    fc_df = pd.DataFrame(forecast_rows)
    out_path = TABLES_DIR / "multan_forecast_2026_27.csv"
    fc_df.to_csv(out_path, index=False)
    logger.info("Saved Multan 2026-27 Forecast & 95%% PI Table -> %s (rows=%d)", out_path, len(fc_df))
    return fc_df


def _generate_advisory_risk_rules(master_df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Evaluate sowing window x affordable fertiliser rules for Multan Division farms."""
    rng = np.random.default_rng(RANDOM_SEED + 7)
    sigma_pred_base = float(np.sqrt(max(bundle.get("gam_resid_sd", 265.0), bundle.get("gam_cv_rmse", 282.0))**2 + 2 * (55.0**2)))

    sowing_regimes = [
        ("Optimal (Nov 1-20)", 12.0),
        ("Moderate Delay (Nov 21-Dec 5)", 27.0),
        ("Late Sowing (>Dec 5)", 40.0),
    ]
    fertiliser_regimes = [
        ("Low-Input (N=90, P=45)", 90.0, 45.0),
        ("Affordable Balanced (N=135, P=65)", 135.0, 65.0),
        ("Recommended High (N=160, P=80)", 160.0, 80.0),
        ("Excessive Over-Dose (N=210, P=105)", 210.0, 105.0),
    ]

    # Weather uncertainty: 70% Normal March + 30% Heatwave Risk
    n_mc = 2500
    is_heatwave = rng.random(n_mc) < 0.30
    march_temp_mc = np.where(is_heatwave, rng.normal(34.6, 0.65, n_mc), rng.normal(31.8, 0.75, n_mc))
    rain_mc = np.clip(
        np.where(is_heatwave, rng.normal(34.0, 6.0, n_mc), rng.normal(46.0, 9.0, n_mc)),
        12.0,
        110.0,
    )
    dist_mc = rng.choice(MULTAN_DIVISION_DISTRICTS, size=n_mc)
    soil_mc = rng.choice(["Silt Loam", "Clay Loam", "Loam"], size=n_mc, p=[0.45, 0.35, 0.20])

    kg_to_mds = MAUND_METRIC_KG * ACRES_PER_HECTARE
    rule_rows: list[dict] = []

    for sow_label, sow_day in sowing_regimes:
        for fert_label, n_dose, p_dose in fertiliser_regimes:
            sim_df = pd.DataFrame(
                {
                    "district": dist_mc,
                    "soil_type": soil_mc,
                    "irrigation_count": np.full(n_mc, 4.0),
                    "time_idx": np.full(n_mc, 9.35),  # Damped 3-step horizon (2023-24 -> 2026-27, phi=0.65)
                    "nitrogen_kg_ha": np.full(n_mc, n_dose),
                    "phosphorus_kg_ha": np.full(n_mc, p_dose),
                    "sowing_days_after_nov1": np.full(n_mc, sow_day),
                    "march_max_temp_c": march_temp_mc,
                    "seasonal_rainfall_mm": rain_mc,
                }
            )
            mu_hat, se_hat = _predict_gam_with_se(bundle, sim_df)
            y_sim = np.clip(rng.normal(mu_hat, np.sqrt(se_hat ** 2 + sigma_pred_base ** 2)), 1400.0, 5800.0)

            exp_y = float(np.mean(y_sim))
            pi_lo = float(np.percentile(y_sim, 2.5))
            pi_hi = float(np.percentile(y_sim, 97.5))
            p10_y = float(np.percentile(y_sim, 10.0))
            prob_low = float(np.mean(y_sim < DOWNSIDE_THRESHOLD_KG_HA) * 100.0)

            fert_cost = n_dose * NITROGEN_PKR_PER_KG + p_dose * PHOSPHORUS_PKR_PER_KG
            net_margin = exp_y * WHEAT_SUPPORT_PRICE_PKR_PER_KG - fert_cost
            p10_margin = p10_y * WHEAT_SUPPORT_PRICE_PKR_PER_KG - fert_cost

            rule_rows.append(
                {
                    "sowing_window": sow_label,
                    "fertiliser_strategy": fert_label,
                    "nitrogen_kg_ha": n_dose,
                    "phosphorus_kg_ha": p_dose,
                    "expected_yield_kg_ha": round(exp_y, 1),
                    "expected_mds_acre": round(exp_y / kg_to_mds, 2),
                    "pi_95_lower_kg_ha": round(pi_lo, 1),
                    "pi_95_upper_kg_ha": round(pi_hi, 1),
                    "p10_worst_case_kg_ha": round(p10_y, 1),
                    "prob_below_3200_pct": round(prob_low, 1),
                    "fertiliser_cost_pkr_ha": round(fert_cost, 0),
                    "expected_net_margin_pkr_ha": round(net_margin, 0),
                    "p10_net_margin_pkr_ha": round(p10_margin, 0),
                }
            )

    rules_df = pd.DataFrame(rule_rows)
    best_margin = rules_df["expected_net_margin_pkr_ha"].max()

    def _tag_rule(r):
        if r["sowing_window"] == "Optimal (Nov 1-20)" and r["fertiliser_strategy"] == "Affordable Balanced (N=135, P=65)":
            return "PRIMARY ADVISORY (Best Risk-Cost Balance)"
        if r["expected_net_margin_pkr_ha"] >= best_margin - 4500 and r["prob_below_3200_pct"] <= 15.0:
            return "HIGH-RETURN OPTION (If Budget Permits)"
        if r["sowing_window"] == "Late Sowing (>Dec 5)":
            return "HIGH DOWNSIDE RISK (Avoid Delay)"
        if "Excessive" in r["fertiliser_strategy"]:
            return "INEFFICIENT OVER-SPEND (Diminishing Returns)"
        return "MODERATE / FALLBACK"

    rules_df["advisory_tier"] = rules_df.apply(_tag_rule, axis=1)
    out_path = TABLES_DIR / "fertiliser_sowing_risk_rules.csv"
    rules_df.to_csv(out_path, index=False)
    logger.info("Saved Fertiliser & Sowing Risk-Rule Matrix -> %s (rows=%d)", out_path, len(rules_df))
    return rules_df


def _plot_07_forecast_and_risk(fc_df: pd.DataFrame, rules_df: pd.DataFrame) -> None:
    """Figure 7: 2-Panel Multan 2026-27 Forecast Intervals & Sowing/Fertiliser Risk Trade-off."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))

    # Panel A: 2026-27 Forecast with 95% Prediction Intervals
    ax = axes[0]
    scen_order = [
        ("Cool Favorable Spring (-1.2°C)", "#059669", -0.22),
        ("Normal Spring (Baseline)", "#2563eb", 0.0),
        ("Heatwave Stress (+2.5°C March)", "#dc2626", +0.22),
    ]
    x_base = np.arange(len(MULTAN_DIVISION_DISTRICTS))

    for scen_name, color, dx in scen_order:
        sub = fc_df[fc_df["scenario"] == scen_name].set_index("district").reindex(MULTAN_DIVISION_DISTRICTS)
        y_mean = sub["expected_yield_kg_ha"].to_numpy()
        err_lo = y_mean - sub["pi_95_lower_kg_ha"].to_numpy()
        err_hi = sub["pi_95_upper_kg_ha"].to_numpy() - y_mean
        ax.errorbar(
            x_base + dx, y_mean, yerr=[err_lo, err_hi],
            fmt="o", color=color, ecolor=color, elinewidth=2.0, capsize=4.5, markersize=7,
            label=scen_name,
        )

    ax.axhline(DOWNSIDE_THRESHOLD_KG_HA, color="#991b1b", linestyle="--", linewidth=1.4, label="Break-Even Risk Floor (3,200 kg/ha)")
    ax.set_xticks(x_base)
    ax.set_xticklabels(MULTAN_DIVISION_DISTRICTS, fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Forecasted Wheat Yield (kg / hectare)")
    ax.set_title("A. Multan Division 2026-27 Forecasts (Mean & 95% Prediction Intervals)")
    ax.set_ylim(2500, 4800)
    ax.legend(loc="lower left", fontsize=8.5, frameon=True, facecolor="white")
    ax.grid(True, linestyle=":", alpha=0.6)

    # Panel B: Net Margin vs Downside Risk
    ax2 = axes[1]
    sow_colors = {
        "Optimal (Nov 1-20)": "#059669",
        "Moderate Delay (Nov 21-Dec 5)": "#d97706",
        "Late Sowing (>Dec 5)": "#dc2626",
    }
    fert_markers = {
        "Low-Input (N=90, P=45)": "v",
        "Affordable Balanced (N=135, P=65)": "o",
        "Recommended High (N=160, P=80)": "s",
        "Excessive Over-Dose (N=210, P=105)": "X",
    }

    for _, row in rules_df.iterrows():
        ax2.scatter(
            row["prob_below_3200_pct"],
            row["expected_net_margin_pkr_ha"] / 1000.0,
            color=sow_colors[row["sowing_window"]],
            marker=fert_markers[row["fertiliser_strategy"]],
            s=115, edgecolors="#111827", linewidths=0.8, alpha=0.92,
        )

    prim = rules_df[rules_df["advisory_tier"].str.startswith("PRIMARY")].iloc[0]
    ax2.annotate(
        f"Primary Advisory:\nNov 1-20 + N135/P65\nNet: PKR {prim['expected_net_margin_pkr_ha']/1000:.0f}k/ha\nRisk: {prim['prob_below_3200_pct']:.1f}%",
        xy=(prim["prob_below_3200_pct"], prim["expected_net_margin_pkr_ha"] / 1000.0),
        xytext=(prim["prob_below_3200_pct"] + 16, prim["expected_net_margin_pkr_ha"] / 1000.0 - 20),
        fontsize=8.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#ecfdf5", edgecolor="#059669", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#059669", lw=1.4),
    )

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markersize=9, label=lbl)
        for lbl, col in sow_colors.items()
    ] + [
        Line2D([0], [0], marker=mk, color="w", markerfacecolor="#4b5563", markeredgecolor="#111827", markersize=8.5, label=fl.split(" (")[0])
        for fl, mk in fert_markers.items()
    ]
    ax2.legend(handles=handles, loc="lower left", fontsize=8.0, frameon=True, facecolor="white", ncol=2)
    ax2.set_xlabel("Downside Risk: Probability of Yield < 3,200 kg/ha (%)")
    ax2.set_ylabel("Expected Net Margin Over Fertiliser (PKR '000 / ha)")
    ax2.set_title("B. Risk-Return Trade-Off: Sowing Window × Fertiliser Dose")
    ax2.grid(True, linestyle=":", alpha=0.6)

    fig.suptitle("Multan Division Decision-Support: 2026-27 Uncertainty Forecasts & Risk-Managed Agronomy", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_fig = FIGURES_DIR / "07_multan_2026_27_forecast_intervals.png"
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Figure 7 -> %s", out_fig)


def run_forecast_and_risk() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute Step 4 forecasting, 95% PI calculation, and risk-rule evaluation."""
    logger.info("=== STEP 4: Multan 2026-27 Forecasts, 95% PI & Risk Advisory Rules ===")
    master_path = PROCESSED_DIR / "farm_panel_clean_master.csv"
    bundle_path = MODELS_DIR / "gam_model_bundle.pkl"

    if not master_path.exists() or not bundle_path.exists():
        raise FileNotFoundError("Missing master dataset or fitted GAM bundle! Run Steps 1-3 first.")

    master_df = pd.read_csv(master_path)
    with open(bundle_path, "rb") as f:
        bundle = pickle.load(f)

    fc_df = _generate_multan_forecasts(master_df, bundle)
    rules_df = _generate_advisory_risk_rules(master_df, bundle)
    _plot_07_forecast_and_risk(fc_df, rules_df)

    logger.info(
        "\n--- 2026-27 Multan Baseline Forecast ---\n%s",
        fc_df[fc_df["scenario"] == "Normal Spring (Baseline)"][
            ["district", "expected_yield_kg_ha", "pi_95_lower_kg_ha", "pi_95_upper_kg_ha", "expected_mds_acre", "prob_below_3200_pct"]
        ].to_string(index=False),
    )
    logger.info("Step 4 completed successfully.")
    return fc_df, rules_df


if __name__ == "__main__":
    run_forecast_and_risk()