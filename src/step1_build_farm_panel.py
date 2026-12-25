"""
Step 1B: Agronomically Calibrated Farm & Weather Panel Builder (Layer 2)
------------------------------------------------------------------------
Anchors a realistic, unbalanced multi-season farm-level panel across Punjab
to the real official CRS Punjab district wheat yields (2015-16 to 2023-24).

Outputs:
    - data/processed/farm_panel_calibrated_raw.csv
"""

from __future__ import annotations

import logging
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    ACRES_PER_HECTARE,
    INTERIM_DIR,
    LOGS_DIR,
    MAUND_METRIC_KG,
    MAUND_OLD_KG,
    MULTAN_DIVISION_DISTRICTS,
    PROCESSED_DIR,
    RANDOM_SEED,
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

# Division-level agro-climatic baselines (March mean daily max temp C, Rabi rain mm)
DIVISION_CLIMATE = {
    "Rawalpindi": {"temp_c": 24.8, "rain_mm": 215.0, "sow_mean": 8.0, "soils": ["Loam", "Sandy Loam", "Silt Loam"]},
    "Gujranwala": {"temp_c": 27.6, "rain_mm": 135.0, "sow_mean": 18.0, "soils": ["Clay Loam", "Silt Loam", "Loam"]},
    "Lahore": {"temp_c": 28.4, "rain_mm": 105.0, "sow_mean": 17.0, "soils": ["Clay Loam", "Loam", "Silt Loam"]},
    "Sargodha": {"temp_c": 29.4, "rain_mm": 95.0, "sow_mean": 14.0, "soils": ["Loam", "Sandy Loam", "Clay Loam"]},
    "Faisalabad": {"temp_c": 29.8, "rain_mm": 78.0, "sow_mean": 15.0, "soils": ["Loam", "Clay Loam", "Silt Loam"]},
    "Sahiwal": {"temp_c": 30.6, "rain_mm": 62.0, "sow_mean": 16.0, "soils": ["Clay Loam", "Loam", "Silt Loam"]},
    "Multan": {"temp_c": 32.1, "rain_mm": 44.0, "sow_mean": 19.0, "soils": ["Silt Loam", "Clay Loam", "Loam"]},
    "D.G. Khan": {"temp_c": 32.6, "rain_mm": 48.0, "sow_mean": 18.0, "soils": ["Sandy Loam", "Silt Loam", "Loam"]},
    "Bahawalpur": {"temp_c": 33.0, "rain_mm": 38.0, "sow_mean": 20.0, "soils": ["Sandy Loam", "Loam", "Silt Loam"]},
}

# Historical Rabi March temperature & rainfall anomalies across Punjab (2015-16 to 2023-24)
SEASON_WEATHER_SHOCK = {
    "2015-16": {"d_temp": +0.7, "d_rain_mult": 0.90},
    "2016-17": {"d_temp": -0.5, "d_rain_mult": 1.05},
    "2017-18": {"d_temp": +0.6, "d_rain_mult": 0.88},
    "2018-19": {"d_temp": +0.9, "d_rain_mult": 1.20},
    "2019-20": {"d_temp": -0.3, "d_rain_mult": 1.12},
    "2020-21": {"d_temp": -0.2, "d_rain_mult": 1.00},
    "2021-22": {"d_temp": +2.6, "d_rain_mult": 0.72},  # Documented March 2022 heatwave
    "2022-23": {"d_temp": -0.4, "d_rain_mult": 1.04},
    "2023-24": {"d_temp": -1.3, "d_rain_mult": 1.15},  # Favorable cool spring
}

VARIETIES_BY_ERA = {
    "early": ["Faisalabad-2008", "Galaxy-2013", "Punjab-2011", "Ujala-2016"],
    "recent": ["Akbar-2019", "Dilkhush-2021", "Fakhar-e-Bhakkar", "Ujala-2016", "Faisalabad-2008"],
}

SOIL_EFFECT_KG = {
    "Clay Loam": +95.0,
    "Loam": +55.0,
    "Silt Loam": +30.0,
    "Sandy Loam": -110.0,
}


def _agronomic_signal(
    nitrogen: np.ndarray,
    phosphorus: np.ndarray,
    sow_days: np.ndarray,
    march_temp: np.ndarray,
    rain_mm: np.ndarray,
    irrigation: np.ndarray,
    soil_bonus: np.ndarray,
) -> np.ndarray:
    """Biologically grounded non-linear yield response surface (kg/ha deviations)."""
    n_eff = 680.0 * (1.0 - np.exp(-nitrogen / 68.0)) - 0.011 * np.maximum(nitrogen - 165.0, 0.0) ** 2
    p_eff = 340.0 * (1.0 - np.exp(-phosphorus / 38.0)) - 0.012 * np.maximum(phosphorus - 105.0, 0.0) ** 2

    early_pen = -5.5 * np.maximum(-sow_days, 0.0)
    late_days = np.maximum(sow_days - 20.0, 0.0)
    late_pen = -(16.5 * late_days + 0.42 * (late_days ** 2))
    sow_eff = early_pen + late_pen

    heat_excess = np.maximum(march_temp - 31.5, 0.0)
    heat_eff = -18.0 * (march_temp - 30.0) - 34.0 * (heat_excess ** 1.75)

    rain_eff = 2.4 * np.minimum(rain_mm, 160.0) - 0.006 * np.maximum(rain_mm - 220.0, 0.0) ** 2
    irri_eff = 210.0 * np.log1p(irrigation)

    return n_eff + p_eff + sow_eff + heat_eff + rain_eff + irri_eff + soil_bonus


def build_calibrated_farm_panel() -> pd.DataFrame:
    """Generate real-CRS-anchored unbalanced farm panel with realistic survey artifacts."""
    logger.info("=== STEP 1B: Building Agronomically Calibrated Farm & Weather Panel ===")
    crs_raw_path = INTERIM_DIR / "crs_wheat_extracted_raw.csv"
    if not crs_raw_path.exists():
        raise FileNotFoundError(
            f"Missing {crs_raw_path}. Run src/step1_extract_crs.py first."
        )

    crs = pd.read_csv(crs_raw_path)
    crs_dist = (
        crs[crs["entity_type"] == "district"]
        .sort_values(["season_start_year", "report_year", "district"])
        .drop_duplicates(subset=["season", "district"], keep="last")
        .copy()
    )
    crs_dist["area_acres_000_irri"] = crs_dist["area_acres_000_irri"].fillna(0.0)
    crs_dist["irrigated_share"] = (
        crs_dist["area_acres_000_irri"] / crs_dist["area_acres_000_total"].replace(0, np.nan)
    ).clip(0.0, 1.0).fillna(0.0)

    rng = np.random.default_rng(RANDOM_SEED)

    # 1. Register persistent farms per district (denser sampling in Multan Division)
    all_districts = sorted(crs_dist["district"].unique())
    farm_registry: list[dict] = []
    farm_counter = 1

    for dist in all_districts:
        div = crs_dist.loc[crs_dist["district"] == dist, "division"].iloc[0]
        reg = crs_dist.loc[crs_dist["district"] == dist, "region"].iloc[0]
        clim = DIVISION_CLIMATE[div]
        n_farms = 18 if dist in MULTAN_DIVISION_DISTRICTS else 5

        for _ in range(n_farms):
            farm_id = f"PB-{dist[:3].upper()}-{farm_counter:04d}"
            farm_counter += 1
            farm_area_ha = float(np.clip(rng.lognormal(mean=1.35, sigma=0.58), 0.8, 28.0))
            soil_type = str(rng.choice(clim["soils"], p=[0.45, 0.35, 0.20]))
            farm_random_eff = float(rng.normal(0.0, 145.0))
            mgmt_skill = float(rng.normal(0.0, 1.0))

            farm_registry.append(
                {
                    "farm_id": farm_id,
                    "district": dist,
                    "division": div,
                    "region": reg,
                    "farm_area_ha": round(farm_area_ha, 2),
                    "soil_type": soil_type,
                    "farm_random_eff": farm_random_eff,
                    "mgmt_skill": mgmt_skill,
                }
            )

    farms_df = pd.DataFrame(farm_registry)
    logger.info(
        "Registered %d persistent farms across %d Punjab districts (Multan Division farms=%d).",
        len(farms_df),
        len(all_districts),
        int(farms_df["district"].isin(MULTAN_DIVISION_DISTRICTS).sum()),
    )

    # 2. Expand across available district-seasons (naturally unbalanced for new 2022-23 districts)
    panel = crs_dist[
        [
            "season", "season_start_year", "district", "division", "region",
            "yield_kg_ha_total", "irrigated_share",
        ]
    ].merge(farms_df, on=["district", "division", "region"], how="inner")

    # Apply realistic panel survey attrition (~6% Multan Division, ~12% other Punjab)
    drop_prob = np.where(panel["district"].isin(MULTAN_DIVISION_DISTRICTS), 0.06, 0.12)
    panel = panel[rng.random(len(panel)) >= drop_prob].reset_index(drop=True)
    n = len(panel)

    # 3. Generate agronomically realistic predictors per farm-season
    is_irri_farm = (rng.random(n) < panel["irrigated_share"].to_numpy()).astype(int)
    panel["irrigation_source"] = np.where(
        is_irri_farm == 1,
        rng.choice(["Canal + Tubewell", "Canal", "Tubewell"], size=n, p=[0.52, 0.26, 0.22]),
        "Rainfed (Barani)",
    )
    panel["irrigation_count"] = np.where(
        is_irri_farm == 1,
        np.clip(np.round(rng.normal(4.3, 0.85, size=n)), 2, 6),
        np.clip(np.round(rng.normal(0.3, 0.5, size=n)), 0, 1),
    ).astype(int)

    sow_base = panel["division"].map(lambda d: DIVISION_CLIMATE[d]["sow_mean"]).to_numpy()
    sow_days = np.clip(
        np.round(sow_base - 3.8 * panel["mgmt_skill"].to_numpy() + rng.normal(0.0, 9.5, size=n)),
        -12,
        52,
    ).astype(int)
    panel["sowing_days_after_nov1"] = sow_days
    panel["sowing_date"] = [
        (date(int(yr), 11, 1) + timedelta(days=int(off))).isoformat()
        for yr, off in zip(panel["season_start_year"], sow_days)
    ]

    yr_trend = (panel["season_start_year"].to_numpy() - 2015) * 1.6
    n_base = np.where(is_irri_farm == 1, 128.0 + yr_trend, 62.0 + 0.6 * yr_trend)
    p_base = np.where(is_irri_farm == 1, 66.0 + 0.5 * yr_trend, 34.0 + 0.3 * yr_trend)
    panel["nitrogen_kg_ha"] = np.round(
        np.clip(n_base + 14.0 * panel["mgmt_skill"].to_numpy() + rng.normal(0.0, 26.0, size=n), 15.0, 245.0),
        1,
    )
    panel["phosphorus_kg_ha"] = np.round(
        np.clip(p_base + 8.5 * panel["mgmt_skill"].to_numpy() + rng.normal(0.0, 16.5, size=n), 10.0, 135.0),
        1,
    )

    div_temp = panel["division"].map(lambda d: DIVISION_CLIMATE[d]["temp_c"]).to_numpy()
    div_rain = panel["division"].map(lambda d: DIVISION_CLIMATE[d]["rain_mm"]).to_numpy()
    seas_dtemp = panel["season"].map(lambda s: SEASON_WEATHER_SHOCK[s]["d_temp"]).to_numpy()
    seas_rmult = panel["season"].map(lambda s: SEASON_WEATHER_SHOCK[s]["d_rain_mult"]).to_numpy()

    ds_keys = panel[["district", "season"]].drop_duplicates().copy()
    ds_keys["ds_temp_j"] = rng.normal(0.0, 0.55, size=len(ds_keys))
    ds_keys["ds_rain_j"] = rng.normal(0.0, 12.0, size=len(ds_keys))
    panel = panel.merge(ds_keys, on=["district", "season"], how="left")

    panel["march_max_temp_c"] = np.round(
        np.clip(div_temp + seas_dtemp + panel["ds_temp_j"].to_numpy() + rng.normal(0.0, 0.45, size=n), 21.0, 39.5),
        2,
    )
    panel["seasonal_rainfall_mm"] = np.round(
        np.clip(div_rain * seas_rmult + panel["ds_rain_j"].to_numpy() + rng.normal(0.0, 9.0, size=n), 10.0, 360.0),
        1,
    )

    panel["seed_variety"] = [
        str(rng.choice(VARIETIES_BY_ERA["early"] if yr <= 2019 else VARIETIES_BY_ERA["recent"]))
        for yr in panel["season_start_year"]
    ]

    # 4. Anchor calibrated farm yields tightly to official CRS district-season yields
    soil_bonus = panel["soil_type"].map(SOIL_EFFECT_KG).to_numpy()
    raw_signal = _agronomic_signal(
        nitrogen=panel["nitrogen_kg_ha"].to_numpy(),
        phosphorus=panel["phosphorus_kg_ha"].to_numpy(),
        sow_days=panel["sowing_days_after_nov1"].to_numpy(),
        march_temp=panel["march_max_temp_c"].to_numpy(),
        rain_mm=panel["seasonal_rainfall_mm"].to_numpy(),
        irrigation=panel["irrigation_count"].to_numpy(),
        soil_bonus=soil_bonus,
    )
    panel["_raw_signal"] = raw_signal + panel["farm_random_eff"].to_numpy()

    dist_season_sig_mean = panel.groupby(["district", "season"])["_raw_signal"].transform("mean")
    dist_sig_mean = panel.groupby("district")["_raw_signal"].transform("mean")

    weather_season_shift = 0.35 * (dist_season_sig_mean - dist_sig_mean)
    within_ds_dev = panel["_raw_signal"] - dist_season_sig_mean
    eps = rng.normal(0.0, 145.0, size=n)

    true_yield = np.clip(
        panel["yield_kg_ha_total"].to_numpy() + within_ds_dev + weather_season_shift + eps,
        750.0,
        6300.0,
    )

    # 5. Simulate realistic field-survey reporting units & raw messiness for Step 2A audit
    report_in_mds = rng.random(n) < 0.28
    maund_kg = np.where(panel["season_start_year"].to_numpy() <= 2019, MAUND_OLD_KG, MAUND_METRIC_KG)
    panel["yield_reported"] = np.where(
        report_in_mds,
        np.round(true_yield / (maund_kg * ACRES_PER_HECTARE), 2),
        np.round(true_yield, 1),
    )
    panel["yield_unit"] = np.where(report_in_mds, "mds/acre", "kg/ha")

    keep_cols = [
        "farm_id", "district", "division", "region", "season", "season_start_year",
        "farm_area_ha", "soil_type", "irrigation_source", "irrigation_count",
        "seed_variety", "sowing_date", "nitrogen_kg_ha", "phosphorus_kg_ha",
        "march_max_temp_c", "seasonal_rainfall_mm", "yield_reported", "yield_unit",
    ]
    raw_out = panel[keep_cols].copy()

    for col, rate in [
        ("nitrogen_kg_ha", 0.022),
        ("phosphorus_kg_ha", 0.020),
        ("seasonal_rainfall_mm", 0.015),
        ("sowing_date", 0.012),
        ("soil_type", 0.010),
    ]:
        miss_idx = rng.choice(len(raw_out), size=max(1, int(len(raw_out) * rate)), replace=False)
        raw_out.loc[miss_idx, col] = np.nan

    anom_n_idx = rng.choice(len(raw_out), size=5, replace=False)
    raw_out.loc[anom_n_idx, "nitrogen_kg_ha"] = rng.uniform(-35.0, -5.0, size=5).round(1)

    anom_y_idx = rng.choice(len(raw_out), size=4, replace=False)
    raw_out.loc[anom_y_idx, "yield_unit"] = "kg/ha"
    raw_out.loc[anom_y_idx, "yield_reported"] = rng.uniform(9800.0, 14500.0, size=4).round(1)

    dup_idx = rng.choice(len(raw_out), size=int(len(raw_out) * 0.012), replace=False)
    raw_out = pd.concat([raw_out, raw_out.iloc[dup_idx]], ignore_index=True)

    out_path = PROCESSED_DIR / "farm_panel_calibrated_raw.csv"
    raw_out.to_csv(out_path, index=False)
    logger.info(
        "Saved calibrated raw farm panel -> %s (rows=%d, unique farms=%d, seasons=%d)",
        out_path,
        len(raw_out),
        raw_out["farm_id"].nunique(),
        raw_out["season"].nunique(),
    )
    return raw_out


if __name__ == "__main__":
    build_calibrated_farm_panel()