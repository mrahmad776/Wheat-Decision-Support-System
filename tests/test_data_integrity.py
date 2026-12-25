"""
Automated Data Integrity & Modeling Pipeline Sanity Tests
---------------------------------------------------------
Run with:
    pytest -v tests/test_data_integrity.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    FIGURES_DIR,
    LOGS_DIR,
    MULTAN_DIVISION_DISTRICTS,
    PROCESSED_DIR,
    REPORTS_DIR,
    SEASONS_ORDERED,
    TABLES_DIR,
)


def test_official_crs_panel_integrity() -> None:
    path = PROCESSED_DIR / "punjab_wheat_official_2015_2024.csv"
    assert path.exists(), "Official CRS processed CSV missing."
    df = pd.read_csv(path)

    assert set(SEASONS_ORDERED).issubset(set(df["season"].unique()))

    dist = df[df["entity_type"] == "district"]
    assert dist["yield_kg_ha_total"].isna().sum() == 0
    assert dist["yield_kg_ha_total"].between(900, 5000).all()

    m_sub = dist[dist["district"].isin(MULTAN_DIVISION_DISTRICTS)]
    assert len(m_sub) == len(MULTAN_DIVISION_DISTRICTS) * len(SEASONS_ORDERED)


def test_clean_farm_master_integrity() -> None:
    path = PROCESSED_DIR / "farm_panel_clean_master.csv"
    assert path.exists(), "Clean master farm panel CSV missing."
    df = pd.read_csv(path)

    assert len(df) >= 1500
    assert df["yield_kg_ha"].isna().sum() == 0
    assert df["nitrogen_kg_ha"].between(0, 320).all()
    assert df["phosphorus_kg_ha"].between(0, 180).all()
    assert df.duplicated(subset=["farm_id", "season"]).sum() == 0

    ds = df.groupby(["district", "season"]).agg(
        farm_mean=("yield_kg_ha", "mean"),
        crs=("official_district_yield_kg_ha", "first"),
    ).dropna()
    assert ds["farm_mean"].corr(ds["crs"]) > 0.95


def test_reconciliation_log_and_models_exist() -> None:
    log_df = pd.read_csv(LOGS_DIR / "reconciliation_log.csv")
    assert len(log_df) >= 10

    comp_df = pd.read_csv(TABLES_DIR / "model_comparison_metrics.csv")
    assert len(comp_df) == 3
    gam_rmse = float(comp_df.loc[comp_df["model"].str.contains("GAM"), "cv5_grouped_rmse"].iloc[0])
    ols_rmse = float(comp_df.loc[comp_df["model"].str.contains("OLS"), "cv5_grouped_rmse"].iloc[0])
    assert gam_rmse < ols_rmse, "GAM should outperform pooled OLS on grouped CV RMSE."


def test_forecasts_figures_and_reports_exist() -> None:
    fc_df = pd.read_csv(TABLES_DIR / "multan_forecast_2024_25.csv")
    assert len(fc_df) == 12
    assert (fc_df["pi_95_lower_kg_ha"] < fc_df["expected_yield_kg_ha"]).all()
    assert (fc_df["expected_yield_kg_ha"] < fc_df["pi_95_upper_kg_ha"]).all()

    rules_df = pd.read_csv(TABLES_DIR / "fertiliser_sowing_risk_rules.csv")
    assert len(rules_df) == 12

    expected_figs = [
        "01_yield_trends_multan_vs_punjab.png",
        "02_district_variability_boxplot.png",
        "03_nonlinear_fertiliser_sowing_eda.png",
        "04_gam_partial_dependence_curves.png",
        "05_model_diagnostics_4panel.png",
        "06_random_effects_blups.png",
        "07_multan_2024_25_forecast_intervals.png",
    ]
    for fn in expected_figs:
        assert (FIGURES_DIR / fn).exists(), f"Missing figure: {fn}"

    assert (REPORTS_DIR / "advisory_brief_en_ur.html").exists()
    assert (REPORTS_DIR / "advisory_brief_executive_en.pdf").exists()