"""MiniLake configuration.

Every *choice* lives here (paths, years, magnitudes, limits), so the source
modules contain only logic. Change a value here, not inside usgs.py.

Lake layout (created automatically on first run):

    lake/
    ├── landing/                     temporary drop zone; emptied after each item succeeds
    │   └── _failed/                 payloads that failed validation, with a reason file
    ├── archive/<dataset>/year=YYYY/ raw payloads, gzip-compressed, never edited
    ├── curated/<dataset>/year=YYYY/ typed + enriched Parquet, rebuildable from archive
    │   └── _rejects/                rows that failed row-level validation
    └── catalog.sqlite               the metadata catalog
"""
import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent      # D:\MiniLake
LAKE = PROJECT_ROOT / "lake"
LANDING = LAKE / "landing"
FAILED = LANDING / "_failed"
ARCHIVE = LAKE / "archive"
CURATED = LAKE / "curated"
REJECTS = CURATED / "_rejects"
CATALOG_DB = LAKE / "catalog.sqlite"

# --- HTTP etiquette --------------------------------------------------------
# API providers ask clients to identify themselves. Set MINILAKE_CONTACT to
# your email before running:  $env:MINILAKE_CONTACT = "you@example.com"
CONTACT = os.environ.get("MINILAKE_CONTACT", "set-MINILAKE_CONTACT@example.com")
USER_AGENT = f"MiniLake/0.1 (student data-lake project; contact: {CONTACT})"
HTTP_TIMEOUT_S = 60          # per request
HTTP_RETRIES = 5             # retries on 429 / 5xx / connection errors
HTTP_BACKOFF_S = 2           # waits 2, 4, 8, 16... seconds between retries

"""MiniLake configuration.

Every *choice* lives here (paths, years, magnitudes, limits), so the source
modules contain only logic. Change a value here, not inside usgs.py.

Lake layout (created automatically on first run):

    lake/
    ├── landing/                     temporary drop zone; emptied after each item succeeds
    │   └── _failed/                 payloads that failed validation, with a reason file
    ├── archive/<dataset>/year=YYYY/ raw payloads, gzip-compressed, never edited
    ├── curated/<dataset>/year=YYYY/ typed + enriched Parquet, rebuildable from archive
    │   └── _rejects/                rows that failed row-level validation
    └── catalog.sqlite               the metadata catalog
"""
import os
from pathlib import Path

# --- Paths -----------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent      # D:\MiniLake
LAKE = PROJECT_ROOT / "lake"
LANDING = LAKE / "landing"
FAILED = LANDING / "_failed"
ARCHIVE = LAKE / "archive"
CURATED = LAKE / "curated"
REJECTS = CURATED / "_rejects"
CATALOG_DB = LAKE / "catalog.sqlite"

# --- HTTP etiquette --------------------------------------------------------
# API providers ask clients to identify themselves. Set MINILAKE_CONTACT to
# your email before running:  $env:MINILAKE_CONTACT = "you@example.com"
CONTACT = os.environ.get("MINILAKE_CONTACT", "set-MINILAKE_CONTACT@example.com")
USER_AGENT = f"MiniLake/0.1 (student data-lake project; contact: {CONTACT})"
HTTP_TIMEOUT_S = 60          # per request
HTTP_RETRIES = 5             # retries on 429 / 5xx / connection errors
HTTP_BACKOFF_S = 2           # waits 2, 4, 8, 16... seconds between retries

# --- Dataset-level metadata (hardcoded: identical for every file) ----------
DATASETS = {
    "earthquakes": {
        "data_class": "structured",
        "domain": "seismology",
        "source": "USGS FDSN Event Web Service",
        "source_url": "https://earthquake.usgs.gov/fdsnws/event/1/",
        "raw_format": "csv",
        "curated_format": "parquet",
        "licence": "Public domain (U.S. Government work)",
        "description": "Worldwide earthquakes of magnitude 5 and above, one file per year, "
                       "fixed columns: time, location, depth, magnitude, place, status.",
    },
    "worldbank": {
        "data_class": "semi-structured",
        "domain": "development",
        "source": "World Bank Indicators API v2",
        "source_url": "https://api.worldbank.org/v2/",
        "raw_format": "json",
        "curated_format": "parquet",
        "licence": "CC BY 4.0",
        "description": "Country development indicators (population, economy, health, "
                       "infrastructure) per country and year; paginated nested JSON with gaps.",
    },
    "wikipedia": {
        "data_class": "unstructured",
        "domain": "seismology",
        "source": "Wikipedia, MediaWiki REST API (Parsoid HTML)",
        "source_url": "https://en.wikipedia.org/w/rest.php/v1/page/",
        "raw_format": "html",
        "curated_format": "parquet + markdown",
        "licence": "CC BY-SA 4.0",
        "description": "Yearly 'List of earthquakes in YYYY' pages: free text with headings and "
                       "bullet lists, cleaned to Markdown; places, organisations and keywords "
                       "extracted with NLP.",
    },
    "wiki_events": {
        "data_class": "structured",
        "domain": "seismology",
        "source": "Tables inside Wikipedia's yearly earthquake lists (derived)",
        "source_url": "https://en.wikipedia.org/w/rest.php/v1/page/",
        "raw_format": "html",
        "curated_format": "parquet",
        "licence": "CC BY-SA 4.0",
        "description": "Deadliest, strongest and monthly earthquake tables read with pandas "
                       "read_html and mapped to one standard schema (date, magnitude, deaths, "
                       "location, country_code...).",
    },
}

# --- USGS earthquake source -------------------------------------------------
USGS_QUERY_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
USGS_COUNT_URL = "https://earthquake.usgs.gov/fdsnws/event/1/count"
USGS_MAX_PER_REQUEST = 20000          # service limit; larger windows are split in halves
USGS_MIN_MAGNITUDE = 5.0
USGS_FIRST_YEAR = 2005
USGS_LAST_YEAR = 2024
USGS_DELAY_S = 0.1                    # polite pause between requests
USGS_COUNT_TOLERANCE = 0.02           # USGS keeps revising; allow 2 % drift between count and query
USGS_REQUIRED_COLUMNS = ["time", "latitude", "longitude", "depth", "mag", "id", "place"]
USGS_NUMERIC_COLUMNS = ["latitude", "longitude", "depth", "mag", "nst", "gap", "dmin", "rms",
                        "horizontalError", "depthError", "magError", "magNst"]
USGS_TIME_COLUMNS = ["time", "updated"]

# --- World Bank indicators (semi-structured, JSON) ---------------------------
# Collection pattern follows the earlier World Bank notebook: validate each code,
# then ONE request per year for all indicators together (needs source=2).
WB_BASE_URL = "https://api.worldbank.org/v2"
WB_ROBOTS_URL = "https://api.worldbank.org/robots.txt"
WB_SOURCE_ID = 2                # World Development Indicators
WB_FIRST_YEAR = 2005
WB_LAST_YEAR = 2024
WB_PER_PAGE = 20000             # a whole year (~270 entities x indicators) fits in one page
WB_MAX_ATTEMPTS = 3             # visible retry loop: waits 2 s, then 4 s
WB_TIMEOUT = (15, 120)          # (connect, read) seconds
WB_DELAY_S = 0.1
# code: (column name, description, theme). Theme = "how vulnerable is a country to a disaster".
WB_INDICATORS = {
    # exposure: how many people, how concentrated
    "SP.POP.TOTL":       ("population_total", "Population, total", "exposure"),
    "EN.POP.DNST":       ("population_density_per_sq_km", "Population density, people per sq km", "exposure"),
    "SP.URB.TOTL.IN.ZS": ("urban_population_pct", "Urban population, % of total", "exposure"),
    # economy: capacity to absorb and rebuild
    "NY.GDP.PCAP.CD":    ("gdp_per_capita_current_usd", "GDP per capita, current US$", "economy"),
    "NY.GDP.PCAP.PP.KD": ("gdp_per_capita_ppp_constant_2021", "GDP per capita, PPP, constant 2021 international $", "economy"),
    # health: capacity to treat casualties
    "SP.DYN.LE00.IN":    ("life_expectancy_years", "Life expectancy at birth, years", "health"),
    "SH.XPD.CHEX.GD.ZS": ("health_expenditure_pct_gdp", "Current health expenditure, % of GDP", "health"),
    "SH.MED.BEDS.ZS":    ("hospital_beds_per_1000", "Hospital beds, per 1,000 people", "health"),
    # infrastructure: power and communication
    "EG.ELC.ACCS.ZS":    ("electricity_access_pct", "Access to electricity, % of population", "infrastructure"),
    "IT.NET.USER.ZS":    ("internet_users_pct", "Individuals using the Internet, % of population", "infrastructure"),
}

# --- Wikipedia yearly earthquake lists (unstructured, HTML) ------------------
WIKI_PAGE_URL = "https://en.wikipedia.org/w/rest.php/v1/page/{title}/html"
WIKI_ROBOTS_URL = "https://en.wikipedia.org/robots.txt"
WIKI_TITLE = "List_of_earthquakes_in_{year}"
WIKI_FIRST_YEAR = 2005
WIKI_LAST_YEAR = 2024
WIKI_DELAY_S = 0.1
WIKI_MAX_ATTEMPTS = 3
WIKI_TIMEOUT = (15, 60)
WIKI_DROP_SECTIONS = {"see also", "references", "external links", "further reading", "notes",
                      "sources", "bibliography", "citations", "footnotes"}
WIKI_TOP_KEYWORDS = 20          # TF-IDF terms kept per page
WIKI_EXTRACT_TABLES = False     # False: text only (tables dropped, only their count is recorded)
                                # True: also read tables into the structured wiki_events dataset
SPACY_MODEL = "en_core_web_sm"

# --- Enrichment --------------------------------------------------------------
H3_FILE_RESOLUTION = 2        # coarse hexagons: "which files cover this area" (file_tags)
H3_EVENT_RESOLUTION = 3       # finer hexagons stored on every curated row
NEAREST_CITY_MAX_KM = 500     # offshore events: use nearest city's country if within this distance
MAG_BANDS = [(5.0, 6.0, "5-6"), (6.0, 7.0, "6-7"), (7.0, 8.0, "7-8"), (8.0, 10.1, "8+")]

# --- Parquet -----------------------------------------------------------------
PARQUET_COMPRESSION = "zstd"
PARQUET_COMPRESSION_LEVEL = 9   # write-once data: spend a little CPU for smaller files