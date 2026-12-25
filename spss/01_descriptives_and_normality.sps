* Encoding: UTF-8.
* ============================================================================
* SCRIPT 01: Descriptives, Normality (Shapiro-Wilk), Correlations & Sowing EDA
* Project  : Punjab Wheat Yield Decision-Support System (Multan Focus)
* ============================================================================

GET FILE='D:\Study Hub\Wheat-Yield-Decision-Support\data\processed\farm_panel_spss.sav'.
DATASET NAME WheatMaster WINDOW=FRONT.

* Assign clean labels for Multan vs Rest of Punjab comparison.
VALUE LABELS is_multan_division
  0 'Rest of Punjab (37 Districts)'
  1 'Multan Division (4 Focus Districts)'.

* Safely convert string grouping columns into labeled numeric codes.
AUTORECODE VARIABLES=district soil_type sowing_window
  /INTO district_code soil_code sow_win_code
  /PRINT.
EXECUTE.

* 1. Descriptive Statistics, 95% CIs, Normality Tests (Shapiro-Wilk), Boxplots & Q-Q Plots.
EXAMINE VARIABLES=yield_kg_ha nitrogen_kg_ha phosphorus_kg_ha sowing_days_after_nov1 march_max_temp_c
  BY is_multan_division
  /PLOT BOXPLOT HISTOGRAM NPPLOT
  /COMPARE GROUPS
  /STATISTICS DESCRIPTIVES EXTREME
  /CINTERVAL 95
  /MISSING LISTWISE
  /NOTOTAL.

* 2. Bivariate Pearson Correlation Matrix (Check Confounding & Collinearity).
CORRELATIONS
  /VARIABLES=yield_kg_ha nitrogen_kg_ha phosphorus_kg_ha sowing_days_after_nov1 march_max_temp_c seasonal_rainfall_mm irrigation_count
  /PRINT=TWOTAIL NOSIG FULL
  /MISSING=PAIRWISE.

* 3. One-Way ANOVA: Yield Differences Across Sowing Windows (Optimal vs Late Delay).
ONEWAY yield_kg_ha BY sow_win_code
  /STATISTICS DESCRIPTIVES HOMOGENEITY BROWNFORSYTHE WELCH
  /MISSING ANALYSIS
  /POSTHOC=GH ALPHA(0.05).

* 4. Auto-Export Clean PDF Output to spss\outputs\.
OUTPUT EXPORT
  /CONTENTS EXPORT=VISIBLE
  /PDF DOCUMENTFILE='D:\Study Hub\Wheat-Yield-Decision-Support\spss\outputs\01_descriptives_output.pdf'.