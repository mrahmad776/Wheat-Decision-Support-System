"""
Master Pipeline Runner: Punjab Wheat Yield Decision-Support System
------------------------------------------------------------------
Executes all pipeline stages (Step 1A -> Step 5) sequentially in a single command.

Usage:
    python run_pipeline.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import LOGS_DIR
from src.step1_extract_crs import run_extraction
from src.step1_build_farm_panel import build_calibrated_farm_panel
from src.step2_clean_and_reconcile import run_cleaning_and_reconciliation
from src.step2_eda_and_design import run_eda_and_design_audit
from src.step3_models_lmm_vs_gam import run_competing_models
from src.step3_diagnostics import run_diagnostics
from src.step4_forecast_and_risk import run_forecast_and_risk
from src.step5_export_advisory import run_export_advisory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "pipeline_execution.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)


def main() -> None:
    t0 = time.perf_counter()
    logger.info("==============================================================")
    logger.info("STARTING END-TO-END PUNJAB WHEAT YIELD DECISION-SUPPORT PIPELINE")
    logger.info("==============================================================")

    run_extraction()
    build_calibrated_farm_panel()
    run_cleaning_and_reconciliation()
    run_eda_and_design_audit()
    run_competing_models()
    run_diagnostics()
    run_forecast_and_risk()
    run_export_advisory()

    elapsed = time.perf_counter() - t0
    logger.info("==============================================================")
    logger.info("ALL PIPELINE STAGES COMPLETED SUCCESSFULLY IN %.1f SECONDS", elapsed)
    logger.info("==============================================================")


if __name__ == "__main__":
    main()