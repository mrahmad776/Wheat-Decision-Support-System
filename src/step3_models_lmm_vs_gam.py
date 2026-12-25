"""
Step 3A: Competing Statistical Models — OLS Baseline vs Linear Mixed-Effects (LMM) vs GAM
-----------------------------------------------------------------------------------------
Fits and compares 3 progressively richer statistical models on the unbalanced
9-season Punjab wheat panel:
  1. Model 0 (OLS Baseline): Pooled linear regression ignoring spatial clustering & curvature.
  2. Model 1 (LMM — Linear Mixed-Effects Model): REML/ML hierarchical model with District
     random intercepts + nested Farm variance components (handles unbalanced panel natively).
  3. Model 2 (GAM — Generalized Additive Model): Penalized B-Spline smooths for Nitrogen,
     Phosphorus, Sowing Delay, March Max Temp, and Rainfall + District & Soil fixed effects.

Outputs:
    - outputs/tables/model_comparison_metrics.csv
    - outputs/tables/lmm_fixed_effects.csv
    - outputs/tables/lmm_district_blups.csv
    - outputs/tables/model_predictions_and_residuals.csv
    - outputs/models/gam_model_bundle.pkl
"""

from __future__ import annotations

import logging
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from statsmodels.gam.api import BSplines, GLMGam

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import settings
from config.settings import LOGS_DIR, PROCESSED_DIR, TABLES_DIR

MODELS_DIR = getattr(settings, "MODELS_DIR", settings.OUTPUT_DIR / "models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "pipeline_execution.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

SMOOTH_COLS = [
    "nitrogen_kg_ha",
    "phosphorus_kg_ha",
    "sowing_days_after_nov1",
    "march_max_temp_c",
    "seasonal_rainfall_mm",
]
SMOOTH_DFS = [7, 6, 7, 6, 6]
SMOOTH_DEGREES = [3, 3, 3, 3, 3]
GAM_ALPHAS = [15.0, 15.0, 12.0, 12.0, 18.0]


def _prepare_model_df(df: pd.DataFrame) -> pd.DataFrame:
    """Create clean modeling features including centered time trend."""
    out = df.copy()
    out["time_idx"] = out["season_start_year"] - 2015
    out["soil_type"] = out["soil_type"].astype(str)
    out["district"] = out["district"].astype(str)
    out["farm_id"] = out["farm_id"].astype(str)
    return out


def _fit_ols(train_df: pd.DataFrame):
    formula = (
        "yield_kg_ha ~ nitrogen_kg_ha + phosphorus_kg_ha + sowing_days_after_nov1 "
        "+ march_max_temp_c + seasonal_rainfall_mm + irrigation_count + time_idx + C(soil_type)"
    )
    return smf.ols(formula, data=train_df).fit()


def _fit_lmm(train_df: pd.DataFrame, reml: bool = True):
    """Fit Linear Mixed-Effects Model with District random intercepts + nested Farm VC."""
    formula = (
        "yield_kg_ha ~ nitrogen_kg_ha + phosphorus_kg_ha + sowing_days_after_nov1 "
        "+ march_max_temp_c + seasonal_rainfall_mm + irrigation_count + time_idx + C(soil_type)"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        md = smf.mixedlm(
            formula,
            data=train_df,
            groups=train_df["district"],
            vc_formula={"farm_id": "0 + C(farm_id)"},
        )
        res = md.fit(reml=reml, method="lbfgs")
    return res


def _predict_lmm(lmm_res, new_df: pd.DataFrame) -> np.ndarray:
    """Predict using fixed effects + district random intercept BLUP (0 for unseen districts)."""
    fe_pred = np.asarray(lmm_res.predict(new_df), dtype=float)
    re_dict = {str(k): float(v.iloc[0]) for k, v in lmm_res.random_effects.items()}
    dist_blup = new_df["district"].map(re_dict).fillna(0.0).to_numpy(dtype=float)
    return fe_pred + dist_blup


def _build_gam_linear_design(df: pd.DataFrame, ref_columns: list[str] | None = None) -> pd.DataFrame:
    """Build parametric linear part of GAM (intercept, irrigation, time trend, soil & district)."""
    lin = pd.DataFrame(index=df.index)
    lin["const"] = 1.0
    lin["irrigation_count"] = df["irrigation_count"].astype(float)
    lin["time_idx"] = df["time_idx"].astype(float)

    soil_dum = pd.get_dummies(df["soil_type"], prefix="soil", drop_first=True, dtype=float)
    dist_dum = pd.get_dummies(df["district"], prefix="dist", drop_first=True, dtype=float)
    lin = pd.concat([lin, soil_dum, dist_dum], axis=1)

    if ref_columns is not None:
        lin = lin.reindex(columns=ref_columns, fill_value=0.0)
    return lin


def _fit_gam(train_df: pd.DataFrame) -> dict:
    """Fit penalized B-Spline Generalized Additive Model (statsmodels GLMGam)."""
    x_smooth = train_df[SMOOTH_COLS].astype(float)
    bounds = {
        col: (float(x_smooth[col].min()), float(x_smooth[col].max()))
        for col in SMOOTH_COLS
    }
    bs = BSplines(x_smooth, df=SMOOTH_DFS, degree=SMOOTH_DEGREES)
    exog_lin = _build_gam_linear_design(train_df)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gam_model = GLMGam(
            endog=train_df["yield_kg_ha"].astype(float),
            exog=exog_lin,
            smoother=bs,
            alpha=GAM_ALPHAS,
            family=sm.families.Gaussian(),
        )
        gam_res = gam_model.fit()

    return {
        "result": gam_res,
        "lin_columns": list(exog_lin.columns),
        "smooth_bounds": bounds,
    }


def _predict_gam(gam_bundle: dict, new_df: pd.DataFrame) -> np.ndarray:
    """Predict from fitted GLMGam bundle with safe range clamping for B-spline basis."""
    exog_lin = _build_gam_linear_design(new_df, ref_columns=gam_bundle["lin_columns"])
    x_smooth = new_df[SMOOTH_COLS].astype(float).copy()
    for col, (lo, hi) in gam_bundle["smooth_bounds"].items():
        x_smooth[col] = x_smooth[col].clip(lo, hi)
    return np.asarray(
        gam_bundle["result"].predict(exog=exog_lin, exog_smooth=x_smooth),
        dtype=float,
    )


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": round(rmse, 2), "mae": round(mae, 2), "r2": round(r2, 4)}


def run_competing_models() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit OLS, LMM, and GAM; run grouped CV & temporal holdout; save artifacts."""
    logger.info("=== STEP 3A: Fitting & Comparing OLS vs LMM vs GAM ===")
    master_path = PROCESSED_DIR / "farm_panel_clean_master.csv"
    if not master_path.exists():
        raise FileNotFoundError(f"Missing {master_path}. Run Step 1 & Step 2A first.")

    df = _prepare_model_df(pd.read_csv(master_path))
    y_all = df["yield_kg_ha"].to_numpy(dtype=float)
    multan_mask = df["is_multan_division"].to_numpy() == 1

    # 1. Fit Full-Sample Models (ML for AIC/BIC comparability; REML for LMM BLUPs)
    ols_res = _fit_ols(df)
    lmm_ml = _fit_lmm(df, reml=False)
    lmm_reml = _fit_lmm(df, reml=True)
    gam_bundle = _fit_gam(df)
    gam_res = gam_bundle["result"]

    pred_ols = np.asarray(ols_res.predict(df), dtype=float)
    pred_lmm = _predict_lmm(lmm_reml, df)
    pred_gam = _predict_gam(gam_bundle, df)

    # 2. 5-Fold Farm-Grouped Cross-Validation (zero farm-level data leakage)
    gkf = GroupKFold(n_splits=5)
    oof_ols = np.zeros(len(df))
    oof_lmm = np.zeros(len(df))
    oof_gam = np.zeros(len(df))

    for fold_i, (tr_idx, va_idx) in enumerate(gkf.split(df, y_all, groups=df["farm_id"]), start=1):
        tr_df = df.iloc[tr_idx]
        va_df = df.iloc[va_idx]

        oof_ols[va_idx] = np.asarray(_fit_ols(tr_df).predict(va_df), dtype=float)
        oof_lmm[va_idx] = _predict_lmm(_fit_lmm(tr_df, reml=True), va_df)
        oof_gam[va_idx] = _predict_gam(_fit_gam(tr_df), va_df)
        logger.info("Completed GroupKFold CV fold %d/5", fold_i)

    # 3. Temporal Holdout Split (Train: 2015-16..2021-22 -> Test: 2022-23..2023-24)
    tr_temp = df[df["season_start_year"] <= 2021].copy()
    te_temp = df[df["season_start_year"] >= 2022].copy()
    y_te = te_temp["yield_kg_ha"].to_numpy(dtype=float)

    temp_ols = _eval_metrics(y_te, np.asarray(_fit_ols(tr_temp).predict(te_temp), dtype=float))
    temp_lmm = _eval_metrics(y_te, _predict_lmm(_fit_lmm(tr_temp, reml=True), te_temp))
    temp_gam = _eval_metrics(y_te, _predict_gam(_fit_gam(tr_temp), te_temp))

    # 4. Assemble Model Comparison Table
    gam_edf = float(gam_res.edf.sum())
    n_obs = len(df)
    gam_llf = float(gam_res.llf)
    gam_aic = -2.0 * gam_llf + 2.0 * gam_edf
    gam_bic = -2.0 * gam_llf + np.log(n_obs) * gam_edf

    lmm_k = len(lmm_ml.params)
    lmm_aic = -2.0 * float(lmm_ml.llf) + 2.0 * lmm_k
    lmm_bic = -2.0 * float(lmm_ml.llf) + np.log(n_obs) * lmm_k

    rows = []
    specs = [
        ("Model 0: Pooled OLS (Baseline)", ols_res.aic, ols_res.bic, float(ols_res.llf), float(ols_res.df_model + 1), pred_ols, oof_ols, temp_ols),
        ("Model 1: Linear Mixed-Effects (LMM)", lmm_aic, lmm_bic, float(lmm_ml.llf), float(lmm_k), pred_lmm, oof_lmm, temp_lmm),
        ("Model 2: Penalized B-Spline GAM", gam_aic, gam_bic, gam_llf, gam_edf, pred_gam, oof_gam, temp_gam),
    ]

    for name, aic, bic, llf, edf, p_in, p_cv, m_temp in specs:
        m_in = _eval_metrics(y_all, p_in)
        m_cv = _eval_metrics(y_all, p_cv)
        m_multan = _eval_metrics(y_all[multan_mask], p_cv[multan_mask])
        rows.append(
            {
                "model": name,
                "effective_df": round(edf, 2),
                "log_likelihood": round(llf, 2),
                "aic": round(aic, 2),
                "bic": round(bic, 2),
                "in_sample_rmse": m_in["rmse"],
                "in_sample_r2": m_in["r2"],
                "cv5_grouped_rmse": m_cv["rmse"],
                "cv5_grouped_mae": m_cv["mae"],
                "cv5_grouped_r2": m_cv["r2"],
                "cv5_multan_rmse": m_multan["rmse"],
                "temporal_holdout_rmse": m_temp["rmse"],
                "temporal_holdout_mae": m_temp["mae"],
            }
        )

    comp_df = pd.DataFrame(rows)
    out_comp = TABLES_DIR / "model_comparison_metrics.csv"
    comp_df.to_csv(out_comp, index=False)
    logger.info("Saved Model Comparison Table -> %s", out_comp)

    # 5. Export LMM Fixed Effects & District Random-Effect BLUPs
    fe_names = list(lmm_reml.fe_params.index)
    fe_ci = lmm_reml.conf_int().loc[fe_names]
    fe_df = pd.DataFrame(
        {
            "term": fe_names,
            "estimate": lmm_reml.fe_params.values.round(4),
            "std_err": lmm_reml.bse_fe.values.round(4),
            "z_stat": lmm_reml.tvalues.loc[fe_names].values.round(3),
            "p_value": lmm_reml.pvalues.loc[fe_names].values.round(5),
            "ci_95_low": fe_ci[0].values.round(4),
            "ci_95_high": fe_ci[1].values.round(4),
        }
    )
    fe_df.to_csv(TABLES_DIR / "lmm_fixed_effects.csv", index=False)

    blup_rows = []
    for dist_name, re_series in lmm_reml.random_effects.items():
        blup_val = float(re_series.iloc[0])
        blup_rows.append(
            {
                "district": str(dist_name),
                "random_intercept_blup_kg_ha": round(blup_val, 2),
                "n_obs": int((df["district"] == str(dist_name)).sum()),
                "is_multan_division": int(str(dist_name) in settings.MULTAN_DIVISION_DISTRICTS),
            }
        )
    blup_df = pd.DataFrame(blup_rows).sort_values("random_intercept_blup_kg_ha", ascending=False)
    blup_df.to_csv(TABLES_DIR / "lmm_district_blups.csv", index=False)

    # 6. Export Predictions & Residuals Table (for Step 3B Diagnostics)
    pred_df = df[
        [
            "farm_id", "district", "division", "region", "season", "season_start_year",
            "is_multan_division", "soil_type", "irrigation_count",
            "nitrogen_kg_ha", "phosphorus_kg_ha", "sowing_days_after_nov1",
            "march_max_temp_c", "seasonal_rainfall_mm", "yield_kg_ha",
        ]
    ].copy()
    pred_df["pred_ols"] = np.round(pred_ols, 2)
    pred_df["resid_ols"] = np.round(y_all - pred_ols, 2)
    pred_df["pred_lmm"] = np.round(pred_lmm, 2)
    pred_df["resid_lmm"] = np.round(y_all - pred_lmm, 2)
    pred_df["pred_gam"] = np.round(pred_gam, 2)
    pred_df["resid_gam"] = np.round(y_all - pred_gam, 2)
    pred_df["oof_gam"] = np.round(oof_gam, 2)
    pred_df["oof_lmm"] = np.round(oof_lmm, 2)
    pred_df.to_csv(TABLES_DIR / "model_predictions_and_residuals.csv", index=False)

    # 7. Save Fitted Model Bundle for Step 3B Curves & Step 4 Forecasting
    bundle_out = {
        "gam_bundle": gam_bundle,
        "lmm_reml_fe": lmm_reml.fe_params.to_dict(),
        "lmm_district_re": {str(k): float(v.iloc[0]) for k, v in lmm_reml.random_effects.items()},
        "lmm_resid_sd": float(np.sqrt(lmm_reml.scale)),
        "gam_resid_sd": float(np.std(y_all - pred_gam, ddof=int(round(gam_edf)))),
        "gam_cv_rmse": float(np.sqrt(mean_squared_error(y_all, oof_gam))),
        "smooth_cols": SMOOTH_COLS,
    }
    with open(MODELS_DIR / "gam_model_bundle.pkl", "wb") as f:
        pickle.dump(bundle_out, f)

    logger.info(
        "\n%s",
        comp_df[
            ["model", "aic", "bic", "cv5_grouped_rmse", "cv5_multan_rmse", "temporal_holdout_rmse"]
        ].to_string(index=False),
    )
    logger.info("Step 3A completed successfully.")
    return comp_df, pred_df


if __name__ == "__main__":
    run_competing_models()