# Punjab Wheat Yield Modeling & Multan Division Seasonal Risk Advisory

An end-to-end, reproducible statistical decision-support pipeline built for Punjab Agriculture Extension Officers (focusing on **Multan, Lodhran, Khanewal, and Vehari**). The project integrates **9 continuous Rabi seasons (2015–16 to 2023–24)** of official Crop Reporting Service (CRS) Punjab wheat records with an agronomically calibrated farm-level panel to compare **Pooled OLS**, **REML Linear Mixed-Effects Models (LMM)**, and **Penalized B-Spline Generalized Additive Models (GAM)**, cross-verified in **IBM SPSS Statistics**.

---

## 1. Two-Layer Data Architecture & Transparency

| Layer | Data Source | Role in Pipeline |
| :--- | :--- | :--- |
| **Layer 1 (100% Official)** | 5 CRS Punjab Final Rabi Estimate PDFs (`2016–17` to `2023–24`) + `FAOSTAT` | Authoritative 9-season district-level Wheat Area, Production, and Yield (`350` clean province/district records; `37` districts through 2021–22 expanding to `41` in 2022–24). |
| **Layer 2 (Calibrated Panel)** | Agronomically calibrated unbalanced farm panel (`1,953` rows, `257` persistent farms, `72` in Multan Division) | Anchored directly to official CRS district yields (`r = 0.9940`) to model farm-level Nitrogen/Phosphorus diminishing returns, post-Nov-20 sowing penalties, and March terminal heat stress (which CRS does not publish at farm level). |

### Key Real-World Data Reconciliation Findings (`outputs/logs/reconciliation_log.csv`)
- **Official Maund Unit Shift:** CRS Punjab changed 1 Maund from `37.3242 kg` (up to 2019–20) to `40.0 kg` (from 2020–21 onward). All yields were harmonized to metric **`kg/ha`** and standardized **`40-kg maunds/acre`** to avoid a ~7.2% artificial trend break.
- **Official PDF Printing Typos Caught:** In `Final Rabi Estimates 2021-22.pdf`, 2020–21 hectares for **Attock** (`23.15` vs `203.15`k ha) and **Sargodha** (`59.89` vs `207.60`k ha) were recalculated from official acres and verified against the 2020–21 report.
- **Duplicate Source Pages & Administrative Splits:** Auto-skipped duplicated wheat pages (pp. 9–13) in the 2020–21 PDF and preserved the 4 newly split districts (**Kot Addu, Talagang, Murree, Wazirabad**) as an authentic unbalanced panel.
- **Source Scope Conflict:** Flagged and excluded `Wheat Data.xlsx` (mislabelled as "Punjab" while containing All-Pakistan FAOSTAT totals).

---

## 2. Competing Statistical Model Benchmarks

Evaluated via **AIC/BIC**, **5-Fold Farm-Grouped Cross-Validation** (zero farm-level leakage), **Multan Division Subgroup RMSE**, and **Temporal Holdout (Train: 2015–22 → Test: 2022–24)**:

| Model | AIC | BIC | 5-Fold Grouped CV RMSE (kg/ha) | Multan Division RMSE (kg/ha) | Temporal Holdout RMSE (kg/ha) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model 0: Pooled OLS (Baseline)** | 29,140.86 | 29,202.21 | 425.14 | 334.38 | 531.47 |
| **Model 1: REML Linear Mixed-Effects (LMM)** | 28,110.50 | 28,177.43 | 359.08 | 357.79 | 416.52 |
| **Model 2: Penalized B-Spline GAM (Winner)** | **27,384.98** | **27,786.90** | **282.49** | **273.36** | **368.37** |

- **Clustering Proof:** $\text{ICC}_{\text{district}} = 0.725$, $\text{ICC}_{\text{farm}} = 0.753$ (confirmed in both Python REML and SPSS Null Mixed Model), proving naive OLS violates independence.
- **Why GAM Wins:** Captures non-linear diminishing N/P fertiliser returns, accelerating yield losses after Nov 20 sowing, and steep grain-filling losses above 32°C March temperatures.

---

## 3. Multan Division Rabi 2026–27 Forecasts (Baseline Spring)

| District | Expected Yield (kg/ha) | Expected Yield (40-kg mds/ac) | 95% Prediction Interval (kg/ha) | Downside Risk (<3,200 kg/ha) |
| :--- | :---: | :---: | :---: | :---: |
| **Multan** | 3,790.6 | 38.35 | 3,214.5 – 4,383.5 | 2.1% |
| **Lodhran** | 3,935.8 | 39.82 | 3,353.7 – 4,512.5 | 0.6% |
| **Khanewal** | 3,808.0 | 38.53 | 3,222.2 – 4,382.4 | 2.2% |
| **Vehari** | 3,809.4 | 38.54 | 3,246.1 – 4,375.1 | 1.5% |

**Primary Field Advisory Rule:** Prioritize **Nov 1 – Nov 20 sowing** with affordable balanced fertiliser (**N=135 kg/ha, P=65 kg/ha**). Delaying past Dec 5 sharply escalates downside failure risk while over-applying Nitrogen (>165 kg/ha) reduces net margin due to diminishing returns.

---

## 4. Reproducibility & Execution Guide

### Run Full Python Pipeline (1-Click)
```powershell
pip install -r requirements.txt
python run_pipeline.py