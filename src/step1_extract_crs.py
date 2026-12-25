"""
Step 1A: Coordinate-Based Official CRS Punjab Wheat PDF Extractor
-----------------------------------------------------------------
Parses all 5 Crop Reporting Service (CRS) Punjab Rabi Final Estimate PDFs
covering 9 continuous Rabi wheat seasons (2015-16 through 2023-24).

Uses x-coordinate column alignment from header tokens (IRRI, UN-IRRI, TOTAL)
so empty cells never cause column shifts. Verifies district sums against
official Punjab province totals on every single report-season.

Outputs:
    - data/interim/crs_wheat_extracted_raw.csv
"""

from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pdfplumber

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import (
    CRS_PDF_SPECS,
    DISTRICT_CANONICAL,
    DISTRICT_TO_DIVISION,
    INTERIM_DIR,
    LOGS_DIR,
    RAW_DIR,
    SOUTH_PUNJAB_DIVISIONS,
)

# Configure dual logging (console + file)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS_DIR / "pipeline_execution.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

NUM_PATTERN = re.compile(r"^-?\d+(?:\.\d+)?$")


def _extract_page_records(
    page: pdfplumber.page.Page,
    cur_season: str,
    prev_season: str,
    metric: str,
    report_year: str,
) -> list[dict]:
    """Extract current and previous season values from one CRS Wheat table page."""
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False)

    # 1. Identify the 6 primary data column headers: (IRRI, UN-IRRI, TOTAL) x 2
    hdr_candidates = [
        w for w in words
        if w["top"] < 200 and w["text"].upper() in {"IRRI", "UN-IRRI", "TOTAL"}
    ]
    hdr_candidates.sort(key=lambda w: w["top"])

    hdr_row: list[dict] = []
    for w in hdr_candidates:
        same_line = [x for x in hdr_candidates if abs(x["top"] - w["top"]) <= 5.0]
        if len(same_line) >= 6:
            hdr_row = sorted(same_line, key=lambda x: x["x0"])[:6]
            break

    if len(hdr_row) < 6:
        raise ValueError(
            f"Header detection failed for report={report_year}, metric={metric}."
        )

    col_centers = [(w["x0"] + w["x1"]) / 2.0 for w in hdr_row]
    col_step = float(np.median(np.diff(col_centers)))
    name_max_x = col_centers[0] - col_step * 0.55
    data_max_x = col_centers[5] + col_step * 0.55
    hdr_bottom = max(w["bottom"] for w in hdr_row)

    # 2. Cluster body words into horizontal rows (3.5pt y-tolerance)
    body_words = [w for w in words if w["top"] > hdr_bottom + 2.0]
    body_words.sort(key=lambda w: (w["top"], w["x0"]))

    visual_rows: list[list[dict]] = []
    for w in body_words:
        if not visual_rows or abs(w["top"] - visual_rows[-1][0]["top"]) > 3.5:
            visual_rows.append([w])
        else:
            visual_rows[-1].append(w)

    # 3. Parse Punjab province row and all district rows
    records: list[dict] = []
    for row_words in visual_rows:
        row_words.sort(key=lambda w: w["x0"])
        name_tokens = [
            w["text"] for w in row_words if (w["x0"] + w["x1"]) / 2.0 < name_max_x
        ]
        raw_name = " ".join(name_tokens).strip()
        if not raw_name:
            continue

        norm_name = re.sub(r"\s+", " ", raw_name).strip().lower()
        if norm_name in {"punjab", "the punjab"}:
            entity_type = "province"
            canonical_name = "Punjab"
        elif norm_name in DISTRICT_CANONICAL:
            entity_type = "district"
            canonical_name = DISTRICT_CANONICAL[norm_name]
        else:
            continue

        vals = [np.nan] * 6
        for w in row_words:
            xc = (w["x0"] + w["x1"]) / 2.0
            if name_max_x <= xc <= data_max_x:
                clean_tok = w["text"].replace(",", "").strip()
                if NUM_PATTERN.match(clean_tok):
                    dists = [abs(xc - c) for c in col_centers]
                    col_idx = int(np.argmin(dists))
                    if dists[col_idx] <= col_step * 0.65:
                        vals[col_idx] = float(clean_tok)

        for season_label, offset in ((cur_season, 0), (prev_season, 3)):
            records.append(
                {
                    "report_year": report_year,
                    "season": season_label,
                    "entity_type": entity_type,
                    "district": canonical_name,
                    "raw_name": raw_name,
                    "metric": metric,
                    "irri": vals[offset],
                    "unirri": vals[offset + 1],
                    "total": vals[offset + 2],
                }
            )
    return records


def run_extraction() -> pd.DataFrame:
    """Extract all 5 CRS PDFs, run reconciliation sanity checks, and save interim CSV."""
    logger.info("=== STEP 1A: Extracting CRS Punjab Wheat PDFs ===")
    all_records: list[dict] = []

    for spec in CRS_PDF_SPECS:
        pdf_path = RAW_DIR / spec["file"]
        if not pdf_path.exists():
            raise FileNotFoundError(
                f"Missing raw PDF: {pdf_path}. Please place all 5 CRS PDFs in data/raw/."
            )

        logger.info("Parsing %s (seasons %s & %s)...", spec["file"], spec["prev_season"], spec["cur_season"])
        with pdfplumber.open(pdf_path) as pdf:
            for metric, page_idx in spec["pages"].items():
                recs = _extract_page_records(
                    page=pdf.pages[page_idx],
                    cur_season=spec["cur_season"],
                    prev_season=spec["prev_season"],
                    metric=metric,
                    report_year=spec["report_year"],
                )
                all_records.extend(recs)

    long_df = pd.DataFrame(all_records)

    # Preserve raw spelling audit trail before pivoting
    raw_names_map = (
        long_df.groupby(["report_year", "season", "entity_type", "district"])["raw_name"]
        .first()
        .reset_index()
    )

    wide_df = long_df.pivot_table(
        index=["report_year", "season", "entity_type", "district"],
        columns="metric",
        values=["irri", "unirri", "total"],
        aggfunc="first",
    )
    wide_df.columns = [f"{metric}_{split}" for split, metric in wide_df.columns]
    wide_df = wide_df.reset_index().merge(
        raw_names_map, on=["report_year", "season", "entity_type", "district"], how="left"
    )

    # Enrich with Division & Region metadata
    wide_df["division"] = wide_df["district"].map(DISTRICT_TO_DIVISION).fillna("Punjab")
    wide_df["region"] = wide_df["division"].apply(
        lambda d: "Punjab" if d == "Punjab" else ("South Punjab" if d in SOUTH_PUNJAB_DIVISIONS else "North/Central Punjab")
    )
    wide_df["season_start_year"] = wide_df["season"].str.slice(0, 4).astype(int)

    # Strict Integrity Verification: district area sums MUST match official Punjab total
    for (ry, sn), grp in wide_df.groupby(["report_year", "season"]):
        prov = grp[grp["entity_type"] == "province"]
        dist = grp[grp["entity_type"] == "district"]
        prov_area = float(prov["area_acres_000_total"].iloc[0])
        dist_area = float(dist["area_acres_000_total"].sum())
        area_diff = abs(dist_area - prov_area)
        null_yields = int(dist["yield_kg_ha_total"].isna().sum())

        logger.info(
            "Verified Report %s | Season %s | Districts=%d | Area Sum=%.1f vs Punjab=%.1f (diff=%.1f) | Null Yields=%d",
            ry, sn, len(dist), dist_area, prov_area, area_diff, null_yields,
        )
        assert area_diff <= 1.0, f"Area mismatch in {ry} {sn}: {dist_area} vs {prov_area}"
        assert null_yields == 0, f"Missing district yield values in {ry} {sn}!"

    out_path = INTERIM_DIR / "crs_wheat_extracted_raw.csv"
    wide_df.sort_values(["season_start_year", "report_year", "entity_type", "district"]).to_csv(
        out_path, index=False
    )
    logger.info("Saved raw extracted CRS dataset -> %s (rows=%d)", out_path, len(wide_df))
    return wide_df


if __name__ == "__main__":
    run_extraction()