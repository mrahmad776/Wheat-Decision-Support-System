"""
Centralized configuration for Punjab Wheat Yield Decision-Support Pipeline.
All paths use pathlib for Windows/WSL/Linux portability.
"""

from pathlib import Path

# =============================================================================
# 1. DIRECTORY PATHS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = BASE_DIR / "outputs"
LOGS_DIR = OUTPUT_DIR / "logs"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
REPORTS_DIR = OUTPUT_DIR / "reports"
SPSS_DIR = BASE_DIR / "spss"

for _d in [
    RAW_DIR, INTERIM_DIR, PROCESSED_DIR,
    LOGS_DIR, TABLES_DIR, FIGURES_DIR, REPORTS_DIR, SPSS_DIR / "outputs"
]:
    _d.mkdir(parents=True, exist_ok=True)

# =============================================================================
# 2. REPRODUCIBILITY & CORE CONSTANTS
# =============================================================================
RANDOM_SEED = 42
ACRES_PER_HECTARE = 2.47105381
MAUND_OLD_KG = 37.3242      # Used by CRS Punjab up to Rabi 2019-20
MAUND_METRIC_KG = 40.0      # Used by CRS Punjab from Rabi 2020-21 onward

SEASONS_ORDERED = [
    "2015-16", "2016-17", "2017-18", "2018-19",
    "2019-20", "2020-21", "2021-22", "2022-23", "2023-24",
]

MULTAN_DIVISION_DISTRICTS = ["Multan", "Lodhran", "Khanewal", "Vehari"]
SOUTH_PUNJAB_DIVISIONS = {"Multan", "D.G. Khan", "Bahawalpur"}

# =============================================================================
# 3. CRS PUNJAB PDF SPECIFICATIONS (0-indexed Wheat Table Pages)
#    Note: 2020-21 PDF duplicates Wheat pages 4-8 on pages 9-13;
#    we read pages 4-8 (0-indexed 3..7) to avoid duplicate ingestion.
# =============================================================================
CRS_PDF_SPECS = [
    {
        "file": "FINAL RABI 2016-17.pdf",
        "report_year": "2016-17",
        "cur_season": "2016-17",
        "prev_season": "2015-16",
        "pages": {
            "area_acres_000": 1,
            "prod_tonnes_000": 2,
            "yield_mds_acre": 3,
            "area_hectares_000": 4,
            "yield_kg_ha": 5,
        },
    },
    {
        "file": "Final Rabi Estimates 2018-19.pdf",
        "report_year": "2018-19",
        "cur_season": "2018-19",
        "prev_season": "2017-18",
        "pages": {
            "area_acres_000": 0,
            "prod_tonnes_000": 1,
            "yield_mds_acre": 2,
            "area_hectares_000": 3,
            "yield_kg_ha": 4,
        },
    },
    {
        "file": "Final Rabi Estimates 2020-21.pdf",
        "report_year": "2020-21",
        "cur_season": "2020-21",
        "prev_season": "2019-20",
        "pages": {
            "area_acres_000": 3,
            "prod_tonnes_000": 4,
            "yield_mds_acre": 5,
            "area_hectares_000": 6,
            "yield_kg_ha": 7,
        },
    },
    {
        "file": "Final Rabi Estimates 2021-22.pdf",
        "report_year": "2021-22",
        "cur_season": "2021-22",
        "prev_season": "2020-21",
        "pages": {
            "area_acres_000": 2,
            "area_hectares_000": 3,
            "prod_tonnes_000": 4,
            "yield_mds_acre": 5,
            "yield_kg_ha": 6,
        },
    },
    {
        "file": "Final Rabi Estimates 2023-24.pdf",
        "report_year": "2023-24",
        "cur_season": "2023-24",
        "prev_season": "2022-23",
        "pages": {
            "area_acres_000": 2,
            "prod_tonnes_000": 3,
            "yield_mds_acre": 4,
            "area_hectares_000": 5,
            "yield_kg_ha": 6,
        },
    },
]

# =============================================================================
# 4. CANONICAL DISTRICT SPELLING & DIVISION MAPPING
# =============================================================================
DISTRICT_CANONICAL = {
    "attock": "Attock",
    "rawalpindi": "Rawalpindi",
    "murree": "Murree",
    "muree": "Murree",
    "islamabad": "Islamabad",
    "jhelum": "Jhelum",
    "jehlum": "Jhelum",
    "chakwal": "Chakwal",
    "talagang": "Talagang",
    "sargodha": "Sargodha",
    "khushab": "Khushab",
    "mianwali": "Mianwali",
    "bhakkar": "Bhakkar",
    "faisalabad": "Faisalabad",
    "t.t. singh": "Toba Tek Singh",
    "t.t.singh": "Toba Tek Singh",
    "t.t singh": "Toba Tek Singh",
    "toba tek singh": "Toba Tek Singh",
    "jhang": "Jhang",
    "chiniot": "Chiniot",
    "gujrat": "Gujrat",
    "m.b. din": "Mandi Bahauddin",
    "m.b.din": "Mandi Bahauddin",
    "m.b din": "Mandi Bahauddin",
    "mandi bahauddin": "Mandi Bahauddin",
    "sialkot": "Sialkot",
    "narowal": "Narowal",
    "gujranwala": "Gujranwala",
    "hafizabad": "Hafizabad",
    "wazirabad": "Wazirabad",
    "sheikhupura": "Sheikhupura",
    "nankana sahib": "Nankana Sahib",
    "lahore": "Lahore",
    "kasur": "Kasur",
    "okara": "Okara",
    "sahiwal": "Sahiwal",
    "pakpattan": "Pakpattan",
    "multan": "Multan",
    "lodhran": "Lodhran",
    "khanewal": "Khanewal",
    "vehari": "Vehari",
    "muzaffargarh": "Muzaffargarh",
    "muzzafargargh": "Muzaffargarh",
    "muzzafargarh": "Muzaffargarh",
    "kot addu": "Kot Addu",
    "layyah": "Layyah",
    "d.g. khan": "Dera Ghazi Khan",
    "d.g.khan": "Dera Ghazi Khan",
    "d.g khan": "Dera Ghazi Khan",
    "dera ghazi khan": "Dera Ghazi Khan",
    "rajanpur": "Rajanpur",
    "rajan pur": "Rajanpur",
    "bahawalpur": "Bahawalpur",
    "rahim yar khan": "Rahim Yar Khan",
    "r.y. khan": "Rahim Yar Khan",
    "r.y.khan": "Rahim Yar Khan",
    "bahawalnagar": "Bahawalnagar",
}

DISTRICT_TO_DIVISION = {
    "Attock": "Rawalpindi", "Rawalpindi": "Rawalpindi", "Murree": "Rawalpindi",
    "Islamabad": "Rawalpindi", "Jhelum": "Rawalpindi", "Chakwal": "Rawalpindi",
    "Talagang": "Rawalpindi",
    "Sargodha": "Sargodha", "Khushab": "Sargodha", "Mianwali": "Sargodha",
    "Bhakkar": "Sargodha",
    "Faisalabad": "Faisalabad", "Toba Tek Singh": "Faisalabad",
    "Jhang": "Faisalabad", "Chiniot": "Faisalabad",
    "Gujrat": "Gujranwala", "Mandi Bahauddin": "Gujranwala",
    "Hafizabad": "Gujranwala", "Sialkot": "Gujranwala",
    "Narowal": "Gujranwala", "Gujranwala": "Gujranwala",
    "Wazirabad": "Gujranwala",
    "Sheikhupura": "Lahore", "Nankana Sahib": "Lahore",
    "Lahore": "Lahore", "Kasur": "Lahore",
    "Okara": "Sahiwal", "Sahiwal": "Sahiwal", "Pakpattan": "Sahiwal",
    "Multan": "Multan", "Lodhran": "Multan",
    "Khanewal": "Multan", "Vehari": "Multan",
    "Muzaffargarh": "D.G. Khan", "Kot Addu": "D.G. Khan",
    "Layyah": "D.G. Khan", "Dera Ghazi Khan": "D.G. Khan",
    "Rajanpur": "D.G. Khan",
    "Bahawalpur": "Bahawalpur", "Rahim Yar Khan": "Bahawalpur",
    "Bahawalnagar": "Bahawalpur",
}
# Approximate 2024 Punjab market benchmark rates (PKR)
NITROGEN_PKR_PER_KG = 200.0            # Urea 50 kg bag (~46% N) ~ PKR 4,600
PHOSPHORUS_PKR_PER_KG = 522.0          # DAP 50 kg bag (~46% P2O5) ~ PKR 12,000
WHEAT_SUPPORT_PRICE_PKR_PER_KG = 97.5  # PKR 3,900 per 40-kg maund