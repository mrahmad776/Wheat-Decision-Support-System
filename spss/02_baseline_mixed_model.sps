* Encoding: UTF-8.
* ============================================================================
* SCRIPT 02: Pooled OLS (VIF + Cook's D) & REML Linear Mixed-Effects Model
* Cross-validates Python Step 3A (OLS & LMM) inside IBM SPSS Statistics.
* ============================================================================

GET FILE='D:\Study Hub\Wheat-Yield-Decision-Support\data\processed\farm_panel_spss.sav'.
DATASET NAME WheatMaster WINDOW=FRONT.

COMPUTE time_idx = season_start_year - 2015.
VARIABLE LABELS time_idx 'Season Time Index (0 = 2015-16 to 8 = 2023-24)'.

AUTORECODE VARIABLES=district soil_type
  /INTO district_code soil_code
  /PRINT.
EXECUTE.

* 1. Model 0 — Pooled OLS Baseline + Collinearity (VIF/Tolerance) + Residual Diagnostics.
REGRESSION
  /DESCRIPTIVES MEAN STDDEV CORR SIG N
  /MISSING LISTWISE
  /STATISTICS COEFF OUTS CI(95) R ANOVA COLLIN TOL
  /CRITERIA=PIN(.05) POUT(.10)
  /NOORIGIN
  /DEPENDENT yield_kg_ha
  /METHOD=ENTER nitrogen_kg_ha phosphorus_kg_ha sowing_days_after_nov1 march_max_temp_c seasonal_rainfall_mm irrigation_count time_idx
  /SCATTERPLOT=(*ZRESID ,*ZPRED)
  /RESIDUALS NORMPROB(ZRESID)
  /SAVE PRED RESID COOK.

* 2. Unconditional Null Mixed Model (Verify District-Level ICC in SPSS).
*    Formula: ICC = Var(Intercept) / [Var(Intercept) + Var(Residual)].
MIXED yield_kg_ha
  /CRITERIA=DFMETHOD(SATTERTHWAITE) CIN(95) MXITER(100) MXSTEP(10) SCORING(1) SINGULAR(0.000000000001)
  /FIXED=| SSTYPE(3)
  /METHOD=REML
  /PRINT=SOLUTION TESTCOV
  /RANDOM=INTERCEPT | SUBJECT(district_code) COVTYPE(VC).

* 3. Model 1 — Full Hierarchical Linear Mixed-Effects Model (District Random Intercepts, REML).
MIXED yield_kg_ha BY soil_code WITH nitrogen_kg_ha phosphorus_kg_ha sowing_days_after_nov1 march_max_temp_c seasonal_rainfall_mm irrigation_count time_idx
  /CRITERIA=DFMETHOD(SATTERTHWAITE) CIN(95) MXITER(100) MXSTEP(10) SCORING(1) SINGULAR(0.000000000001)
  /FIXED=soil_code nitrogen_kg_ha phosphorus_kg_ha sowing_days_after_nov1 march_max_temp_c seasonal_rainfall_mm irrigation_count time_idx | SSTYPE(3)
  /METHOD=REML
  /PRINT=G SOLUTION TESTCOV
  /RANDOM=INTERCEPT | SUBJECT(district_code) COVTYPE(VC)
  /SAVE=PRED RESID.

* 4. Auto-Export Clean PDF Output to spss\outputs\.
OUTPUT EXPORT
  /CONTENTS EXPORT=VISIBLE
  /PDF DOCUMENTFILE='D:\Study Hub\Wheat-Yield-Decision-Support\spss\outputs\02_mixed_model_output.pdf'.