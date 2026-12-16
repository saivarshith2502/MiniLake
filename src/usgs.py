"""USGS earthquakes: the structured source of MiniLake.

What this module does, per year (2005-2024 by default):

    USGS API --fetch--> landing --gzip--> archive --curate--> curated Parquet
                                              \\                  \\
                                               +---- metadata ----+--> catalog.sqlite

1. Fetch  : one CSV per year of M5+ earthquakes (count first; split if > 20,000).
2. Land   : write the bytes exactly as received into lake/landing/.
3. Archive: gzip copy in lake/archive/earthquakes/year=YYYY/, checksum-verified.
4. Curate : parse + type + validate rows, enrich every row with country_code,
            h3 cell and magnitude band, write zstd Parquet to lake/curated/.
5. Catalog: register archive + curated files with Layer-1 metadata (sizes, time
            range, checksum, provenance) and Layer-2 metadata (column stats,
            magnitude bands, h3 cells, countries), plus lineage and search text.
6. Clear landing once all of the above succeeded.

Metadata sources:
    hardcoded   -> config.DATASETS (data_class, domain, source, licence, ...)
    per year    -> year partition, request window, fetch time, version
    from data   -> row counts, time range, value ranges, places, bands, cells

Commands (run from the project root, e.g. D:\\MiniLake):
    uv run python src/usgs.py plan                       # counts per year, downloads nothing
    uv run python src/usgs.py ingest --years 2023        # one year
    uv run python src/usgs.py ingest                     # all missing years
    uv run python src/usgs.py ingest --years 2024 --refresh   # new version, old kept
    uv run python src/usgs.py recurate                   # rebuild curated from archive only
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from datetime import datetime, timedelta

import h3
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

import catalog
import config as C
import zones

DATASET = "earthquakes"
TRANSFORM_VERSION = "usgs-curate-1.0"     # bump when curation logic changes


class PayloadError(Exception):
    """A whole downloaded file is unusable (bad status, wrong format, missing columns...)."""


# ---------------------------------------------------------------------------
# HTTP: one Session for the whole run
# ---------------------------------------------------------------------------
class USGSClient:
    """Talks to the USGS FDSN event service through a single requests.Session.

    Why a Session: it keeps the TCP/TLS connection open between requests
    (faster, and kinder to the server), sends our User-Agent on every call,
    and carries one retry policy for all requests.

    Retry policy: on 429 (too many requests), 5xx errors or dropped connections
    the request is repeated up to config.HTTP_RETRIES times, waiting
    HTTP_BACKOFF_S, 2x, 4x ... seconds, and honouring a Retry-After header.

    Use as a context manager so the connection is always closed:
        with USGSClient() as client:
            n = client.count("2023-01-01T00:00:00", "2023-12-31T23:59:59.999")
    """

    def __init__(self, delay_s: float = C.USGS_DELAY_S):
        """Create the session, mount the retry policy and set default headers."""
        self.delay_s = delay_s
        self._last_call = 0.0
        self.session = requests.Session()
        retry = Retry(total=C.HTTP_RETRIES, backoff_factor=C.HTTP_BACKOFF_S,
                      status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",), respect_retry_after_header=True)
        self.session.mount("https://", HTTPAdapter(max_retries=retry))
        self.session.headers.update({"User-Agent": C.USER_AGENT})

    def __enter__(self) -> "USGSClient":
        """Return the client itself for use in a `with` block."""
        return self

    def __exit__(self, *exc) -> None:
        """Close the session's connections when the `with` block ends."""
        self.session.close()

    def _get(self, url: str, params: dict) -> requests.Response:
        """GET with a polite pause between calls; raises on a final non-2xx status."""
        wait = self.delay_s - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()
        resp = self.session.get(url, params=params, timeout=C.HTTP_TIMEOUT_S)
        resp.raise_for_status()
        return resp

    @staticmethod
    def _params(start: str, end: str) -> dict:
        """Query parameters shared by the count and query endpoints."""
        return {"starttime": start, "endtime": end, "minmagnitude": C.USGS_MIN_MAGNITUDE,
                "eventtype": "earthquake", "orderby": "time-asc"}

    def count(self, start: str, end: str) -> int:
        """Number of events the window would return (cheap: no event data sent)."""
        params = {**self._params(start, end), "format": "geojson"}
        params.pop("orderby")
        return int(self._get(C.USGS_COUNT_URL, params).json()["count"])

    def fetch_csv(self, start: str, end: str) -> tuple[bytes, str, dict]:
        """Download one window as CSV.

        Returns:
            (raw bytes, final URL incl. query string, selected response headers)
        """
        resp = self._get(C.USGS_QUERY_URL, {**self._params(start, end), "format": "csv"})
        headers = {k: resp.headers.get(k) for k in ("Content-Type", "Last-Modified", "ETag")}
        return resp.content, resp.url, headers


# ---------------------------------------------------------------------------
# Time windows ("pagination" for a service capped at 20,000 events per call)
# ---------------------------------------------------------------------------
def year_window(year: int) -> tuple[str, str]:
    """First and last instant of a year as USGS-style ISO strings (end is inclusive)."""
    return f"{year}-01-01T00:00:00", f"{year}-12-31T23:59:59.999"


def split_windows(client: USGSClient, start: str, end: str) -> list[tuple[str, str, int]]:
    """Return windows covering [start, end] that each hold at most USGS_MAX_PER_REQUEST events.

    If a window is too big it is cut in half by time and each half is checked
    again (recursively). For M5+ a whole year is far below the limit, so this
    normally returns the year unchanged; the logic is here for smaller magnitudes.

    Returns:
        list of (start, end, expected_count).
    """
    n = client.count(start, end)
    if n <= C.USGS_MAX_PER_REQUEST:
        return [(start, end, n)]
    t0, t1 = datetime.fromisoformat(start), datetime.fromisoformat(end)
    mid = t0 + (t1 - t0) / 2
    left_end = (mid - timedelta(milliseconds=1)).isoformat(timespec="milliseconds")
    return (split_windows(client, start, left_end)
            + split_windows(client, mid.isoformat(timespec="milliseconds"), end))


# ---------------------------------------------------------------------------
# Places: turning "45 km SW of Tokyo, Japan" into the ISO code JP
# ---------------------------------------------------------------------------
class Gazetteer:
    """Offline place lookup built from geonamescache (no network needed).

    Methods, tried in order and recorded per row so you can see how much to
    trust each country_code:
        place_text   - a country or US state is named in USGS's `place` text
        region_name  - a well-known seismic region with no country in its name
                       ("Kermadec Islands", "Banda Sea"), from REGIONS below
        nearest_city - country of the nearest known city, if within NEAREST_CITY_MAX_KM
        unresolved   - none worked (open ocean, e.g. "Mid-Atlantic Ridge"): left empty
                       on purpose rather than guessed
    """

    # Names USGS uses that differ from geonamescache's country names.
    ALIASES = {"turkiye": "TR", "türkiye": "TR", "burma": "MM", "mx": "MX",
               "macedonia": "MK", "north macedonia": "MK", "russian federation": "RU",
               "east timor": "TL", "timor-leste": "TL", "ivory coast": "CI",
               "u.s. virgin islands": "VI", "south sudan": "SS"}

    # Frequent USGS region names that contain no country. Each maps to the
    # country that administers the area (a judgement call, documented here).
    REGIONS = {"kermadec islands": "NZ", "kuril islands": "RU", "sea of okhotsk": "RU",
               "komandorskiye ostrova": "RU", "aleutian islands": "US", "rat islands": "US",
               "fox islands": "US", "andreanof islands": "US", "banda sea": "ID",
               "molucca sea": "ID", "ceram sea": "ID", "talaud islands": "ID",
               "kepulauan": "ID", "andaman islands": "IN", "nicobar islands": "IN",
               "loyalty islands": "NC", "santa cruz islands": "SB", "bonin islands": "JP",
               "ryukyu islands": "JP", "volcano islands": "JP", "easter island": "CL",
               "galapagos": "EC", "galápagos": "EC", "macquarie island": "AU",
               "south sandwich islands": "GS", "samoa islands": "WS", "mariana islands": "MP",
               "hindu kush": "AF", "xizang": "CN", "tibet": "CN", "taiwan region": "TW"}

    def __init__(self):
        """Load countries, US states and ~34,000 cities; build lookup structures."""
        import geonamescache
        from scipy.spatial import cKDTree

        gc = geonamescache.GeonamesCache()
        self.country_names = {iso: c["name"] for iso, c in gc.get_countries().items()}
        self.name_to_iso = {name.lower(): iso for iso, name in self.country_names.items()}
        self.name_to_iso.update(self.ALIASES)
        states = gc.get_us_states()
        self.us_states = {s["name"].lower() for s in states.values()} | {c.lower() for c in states}
        # One regex of all names, longest first, so "Papua New Guinea" wins over "Guinea".
        names = sorted(self.name_to_iso, key=len, reverse=True)
        self._pattern = re.compile(r"\b(" + "|".join(re.escape(n) for n in names) + r")\b")
        # Cities as 3-D unit vectors: nearest neighbour on a sphere without slow trigonometry.
        cities = list(gc.get_cities().values())
        lat = np.radians([c["latitude"] for c in cities])
        lon = np.radians([c["longitude"] for c in cities])
        self._city_country = np.array([c["countrycode"] for c in cities])
        self._tree = cKDTree(np.column_stack([np.cos(lat) * np.cos(lon),
                                              np.cos(lat) * np.sin(lon), np.sin(lat)]))

    def from_place(self, place: str | None) -> tuple[str | None, str | None]:
        """(ISO code, method) from USGS place text; (None, None) if it names nothing known.

        Examples:
            "45 km SW of Tokyo, Japan"   -> ("JP", "place_text")
            "10 km NE of Ridgecrest, CA" -> ("US", "place_text")
            "Kermadec Islands region"    -> ("NZ", "region_name")
        """
        if not place:
            return None, None
        tail = place.rsplit(",", 1)[-1].strip().lower()
        tail = re.sub(r"\s+region$", "", tail)                 # "Japan region" -> "japan"
        if tail in self.name_to_iso:
            return self.name_to_iso[tail], "place_text"
        if tail in self.us_states:                             # "CA", "Alaska" -> US
            return "US", "place_text"
        lowered = place.lower()
        match = self._pattern.search(lowered)                  # "south of the Fiji Islands"
        if match:
            return self.name_to_iso[match.group(1)], "place_text"
        for region, iso in self.REGIONS.items():
            if region in lowered:
                return iso, "region_name"
        return None, None

    def nearest(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Country code of the nearest city for each point, or None if too far away."""
        la, lo = np.radians(lat), np.radians(lon)
        pts = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
        chord, idx = self._tree.query(pts)
        km = 2 * 6371.0 * np.arcsin(np.clip(chord / 2, 0, 1))  # chord length -> great-circle km
        out = self._city_country[idx].astype(object)
        out[km > C.NEAREST_CITY_MAX_KM] = None
        return out

    def name(self, iso: str | None) -> str | None:
        """Display name for an ISO code (None stays None)."""
        return self.country_names.get(iso) if iso else None


# ---------------------------------------------------------------------------
# Validation, typing and enrichment
# ---------------------------------------------------------------------------
def check_payload(payload: bytes, content_type: str | None, expected: int) -> pd.DataFrame:
    """File-level checks; returns the CSV as an all-text DataFrame if it passes.

    Raises PayloadError when the file as a whole cannot be trusted: wrong content
    type, unreadable CSV, missing required columns, or a row count far from what
    the count endpoint promised. Rows are read as text here; typing comes later.
    """
    if not payload.strip():
        raise PayloadError("empty response body")
    if content_type and "csv" not in content_type.lower():
        raise PayloadError(f"expected CSV, got Content-Type {content_type!r}")
    try:
        raw = pd.read_csv(io.BytesIO(payload), dtype=str, keep_default_na=False, na_values=[""])
    except Exception as e:  # noqa: BLE001
        raise PayloadError(f"unreadable CSV: {e}") from e
    missing = [c for c in C.USGS_REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise PayloadError(f"missing required columns: {missing}")
    # USGS revises its catalog continuously, so a small drift between the
    # count call and the query call is normal; a large one means a broken download.
    drift = abs(len(raw) - expected)
    if drift > max(10, C.USGS_COUNT_TOLERANCE * expected):
        raise PayloadError(f"row count {len(raw)} differs from expected {expected}")
    return raw


def type_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Cast text columns to proper types: numbers to float, times to UTC timestamps.

    Times are stored as *naive* UTC (no timezone attached). That keeps DuckDB
    comparisons like time >= '2023-01-01' unambiguous regardless of the
    computer's local timezone.
    """
    df = raw.copy()
    for col in C.USGS_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in C.USGS_TIME_COLUMNS:
        if col in df.columns:
            df[col] = (pd.to_datetime(df[col], utc=True, errors="coerce", format="ISO8601")
                       .dt.tz_localize(None))
    return df


def split_valid(df: pd.DataFrame, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Row-level validation: returns (good rows, rejected rows with a `reason` column).

    A row is rejected if its time is unreadable or outside the requested year,
    coordinates are impossible, or the magnitude is missing / below the minimum.
    """
    reason = pd.Series(pd.NA, index=df.index, dtype="object")
    rules = [
        (df["time"].isna(), "unreadable time"),
        (df["time"].dt.year != year, "time outside requested year"),
        (~df["latitude"].between(-90, 90), "latitude out of range"),
        (~df["longitude"].between(-180, 180), "longitude out of range"),
        (df["mag"].isna(), "missing magnitude"),
        (df["mag"] < C.USGS_MIN_MAGNITUDE - 1e-9, "magnitude below minimum"),
    ]
    for mask, why in rules:
        reason = reason.mask(mask.fillna(True) & reason.isna(), why)   # keep the first reason
    bad = reason.notna()
    return df[~bad].copy(), df[bad].assign(reason=reason[bad])


def magnitude_band(mag: pd.Series) -> pd.Series:
    """Label each magnitude with its band from config.MAG_BANDS ('5-6', '6-7', ...)."""
    out = pd.Series(pd.NA, index=mag.index, dtype="object")
    for low, high, label in C.MAG_BANDS:
        out = out.mask((mag >= low) & (mag < high), label)
    return out


def enrich(df: pd.DataFrame, gaz: Gazetteer, year: int) -> pd.DataFrame:
    """Add query-friendly columns to every row.

    New columns:
        year            partition value (int)
        mag_band        '5-6', '6-7', '7-8', '8+'
        country_code    ISO code, e.g. 'JP'
        country_method  'place_text' | 'region_name' | 'nearest_city' | 'unresolved'
        h3_cell         H3 hexagon (resolution H3_EVENT_RESOLUTION) of the epicentre
    """
    df = df.copy()
    df["year"] = year
    df["mag_band"] = magnitude_band(df["mag"])
    # Place texts repeat a lot, so resolve each distinct text once.
    lookup = {p: gaz.from_place(p) for p in df["place"].dropna().unique()}
    resolved = df["place"].map(lambda p: lookup.get(p, (None, None)))
    codes = resolved.map(lambda r: r[0]).astype("object")
    method = resolved.map(lambda r: r[1] or "unresolved").astype("object")
    todo = codes.isna()
    if todo.any():
        near = gaz.nearest(df.loc[todo, "latitude"].to_numpy(), df.loc[todo, "longitude"].to_numpy())
        codes.loc[todo] = near
        method.loc[todo] = np.where(pd.notna(near), "nearest_city", "unresolved")
    df["country_code"] = codes.astype("object")
    df["country_method"] = method
    df["h3_cell"] = [h3.latlng_to_cell(la, lo, C.H3_EVENT_RESOLUTION)
                     for la, lo in zip(df["latitude"], df["longitude"])]
    return df


# ---------------------------------------------------------------------------
# Metadata (profiling) for the catalog
# ---------------------------------------------------------------------------
def describe_columns(table: pa.Table) -> list[tuple]:
    """(column_name, type, null_count) for every column of an Arrow table."""
    return [(f.name, str(f.type), table.column(f.name).null_count) for f in table.schema]


def column_stats(df: pd.DataFrame) -> list[tuple]:
    """Min/max per numeric and time column -> rows for the file_stats table."""
    stats = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            stats.append((col, _num(s.min()), _num(s.max()), None, None, int(s.isna().sum())))
        elif pd.api.types.is_datetime64_any_dtype(s):
            stats.append((col, None, None, _iso(s.min()), _iso(s.max()), int(s.isna().sum())))
    return stats


def file_tags(df: pd.DataFrame) -> list[tuple]:
    """Labels with counts -> rows for the file_tags table.

    Includes magnitude bands, review status, contributing network, and the H3
    cells (resolution H3_FILE_RESOLUTION) the file covers, used for spatial pruning.
    """
    tags = [("min_magnitude", str(C.USGS_MIN_MAGNITUDE), None)]
    for key, series in (("mag_band", df["mag_band"]), ("status", df.get("status")),
                        ("net", df.get("net"))):
        if series is not None:
            tags += [(key, str(v), int(n)) for v, n in series.value_counts().items()]
    coarse = pd.Series([h3.cell_to_parent(c, C.H3_FILE_RESOLUTION) for c in df["h3_cell"]])
    tags += [("h3_r2", c, int(n)) for c, n in coarse.value_counts().items()]
    return tags


def file_places(df: pd.DataFrame, gaz: Gazetteer) -> list[tuple]:
    """(country_code, country_name, event_count, method) -> rows for file_places."""
    grouped = (df.assign(cc=df["country_code"].fillna("??"))
                 .groupby(["cc", "country_method"]).size())
    return [(None if cc == "??" else cc, gaz.name(None if cc == "??" else cc), int(n), m)
            for (cc, m), n in grouped.items()]


def _num(v):
    """Float or None (SQLite cannot store NaN meaningfully)."""
    return None if pd.isna(v) else float(v)


def _iso(v):
    """Timestamp as ISO string, or None."""
    return None if pd.isna(v) else pd.Timestamp(v).isoformat()


# ---------------------------------------------------------------------------
# Curation: archive -> curated Parquet + catalog
# ---------------------------------------------------------------------------
def write_parquet(df: pd.DataFrame, path) -> pa.Table:
    """Write a DataFrame as zstd-compressed Parquet (via a temp file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression=C.PARQUET_COMPRESSION,
                   compression_level=C.PARQUET_COMPRESSION_LEVEL)
    tmp.replace(path)
    return table


def curate_year(con, gaz: Gazetteer, year: int, batch_id: str | None = None) -> dict:
    """Build the curated Parquet for one year from its current archive file(s).

    Reads only from the archive (never from the API), so it can be re-run at any
    time to rebuild curated after a logic change: the archive is the source of truth.

    Returns:
        small dict with counts for the run summary.
    """
    sources = catalog.current_files(con, DATASET, "archive", year)
    if not sources:
        raise FileNotFoundError(f"no archive file for {year}; run ingest first")
    frames, rejects = [], []
    for src in sources:
        raw = pd.read_csv(io.BytesIO(zones.read_archived(zones.lake_path(src["path"]))),
                          dtype=str, keep_default_na=False, na_values=[""])
        good, bad = split_valid(type_rows(raw), year)
        frames.append(good)
        rejects.append(bad)
    df = enrich(pd.concat(frames, ignore_index=True), gaz, year)
    # Several parts of one year could overlap at their edges; an event id is unique.
    df = df.drop_duplicates(subset="id", keep="last").sort_values("time", ignore_index=True)
    bad = pd.concat(rejects, ignore_index=True)

    part = f"year={year}"
    out = C.CURATED / DATASET / part / f"{DATASET}_{year}.parquet"
    table = write_parquet(df, out)
    if len(bad):
        write_parquet(bad, C.REJECTS / DATASET / part / f"{DATASET}_{year}_rejects.parquet")

    info = C.DATASETS[DATASET]
    with con:   # one transaction: file row, metadata, lineage and search entry together
        file_id = catalog.register_file(
            con,
            record=dict(dataset=DATASET, domain=info["domain"], data_class=info["data_class"],
                        zone="curated", path=zones.rel(out), partition_key="year",
                        partition_value=str(year), raw_format=info["raw_format"],
                        stored_format="parquet", year=year,
                        time_min=_iso(df["time"].min()), time_max=_iso(df["time"].max()),
                        raw_bytes=sum(s["raw_bytes"] for s in sources),
                        stored_bytes=out.stat().st_size, row_count=len(df),
                        column_count=table.num_columns, rejected_rows=len(bad),
                        version=TRANSFORM_VERSION, is_current=1,
                        batch_id=batch_id or sources[0]["batch_id"],
                        source_url=sources[0]["source_url"], fetched_at=sources[0]["fetched_at"]),
            columns=describe_columns(table), stats=column_stats(df),
            tags=file_tags(df), places=file_places(df, gaz))
        catalog.add_lineage(con, file_id, [s["file_id"] for s in sources],
                            "usgs.curate_year", TRANSFORM_VERSION)
        countries = sorted({gaz.name(c) for c in df["country_code"].dropna()} - {None})
        catalog.index_for_search(
            con, file_id, DATASET, f"USGS earthquakes M{C.USGS_MIN_MAGNITUDE:g}+ {year}",
            f"{info['description']} earthquake seismology {year} " + " ".join(countries))
    return {"rows": len(df), "rejected": len(bad), "bytes": out.stat().st_size}


# ---------------------------------------------------------------------------
# Ingestion: API -> landing -> archive -> curate
# ---------------------------------------------------------------------------
def ingest_year(client: USGSClient, con, gaz: Gazetteer, year: int, batch_id: str,
                refresh: bool = False) -> dict:
    """Run the full pipeline for one year. Returns a status dict for the summary.

    Skips the year if a current archive file exists, unless refresh=True; then
    the old version is kept but marked superseded, and a new version is fetched.
    """
    if catalog.current_files(con, DATASET, "archive", year) and not refresh:
        return {"year": year, "status": "skipped"}

    version = zones.stamp()
    windows = split_windows(client, *year_window(year))
    archived = []
    for i, (start, end, expected) in enumerate(windows, start=1):
        part = f"_part{i}" if len(windows) > 1 else ""
        name = f"{DATASET}_{year}{part}_{version}.csv"
        payload, url, headers = client.fetch_csv(start, end)
        landed, meta = zones.land(DATASET, batch_id, name, payload, {
            "source_url": url, "window_start": start, "window_end": end,
            "expected_rows": expected, "response_headers": headers, "fetched_at": zones.now_utc()})
        try:
            raw = check_payload(payload, headers.get("Content-Type"), expected)
        except PayloadError as e:
            # One bad part makes the year incomplete: quarantine every part fetched so far.
            for earlier, _, _ in archived:
                zones.quarantine(earlier, f"sibling part failed: {e}")
            zones.quarantine(landed, str(e))
            return {"year": year, "status": "failed", "reason": str(e)}
        archived.append((landed, meta, raw))

    info = C.DATASETS[DATASET]
    with con:   # register all archive parts of this year in one transaction
        if refresh:
            catalog.supersede(con, DATASET, "archive", year)
        for landed, meta, raw in archived:
            dest, meta = zones.archive(landed, meta, f"year={year}")
            typed = type_rows(raw)
            catalog.register_file(con, record=dict(
                dataset=DATASET, domain=info["domain"], data_class=info["data_class"],
                zone="archive", path=zones.rel(dest), partition_key="year",
                partition_value=str(year), raw_format=info["raw_format"],
                stored_format="csv.gz", year=year,
                time_min=_iso(typed["time"].min()), time_max=_iso(typed["time"].max()),
                raw_bytes=meta["raw_bytes"], stored_bytes=meta["archive_bytes"],
                row_count=len(raw), column_count=raw.shape[1], sha256=meta["sha256"],
                version=version, is_current=1, batch_id=batch_id,
                source_url=meta["source_url"], fetched_at=meta["fetched_at"]),
                columns=[(c, "text", int(raw[c].isna().sum())) for c in raw.columns])

    # The archive copy is verified and registered, so landing can be cleared.
    # Curation reads from the archive, never from landing.
    for landed, _, _ in archived:
        zones.clear_landing(landed)
    result = curate_year(con, gaz, year, batch_id)
    raw_bytes = sum(m["raw_bytes"] for _, m, _ in archived)
    return {"year": year, "status": "fetched", "raw_bytes": raw_bytes, **result}


def parse_years(spec: str | None) -> list[int]:
    """'2023' -> [2023]; '2015-2017' -> [2015, 2016, 2017]; '2015,2018' -> [2015, 2018]."""
    if not spec:
        return list(range(C.USGS_FIRST_YEAR, C.USGS_LAST_YEAR + 1))
    years: list[int] = []
    for chunk in spec.split(","):
        if "-" in chunk:
            a, b = (int(x) for x in chunk.split("-"))
            years += list(range(a, b + 1))
        else:
            years.append(int(chunk))
    return years


def cmd_plan(years: list[int]) -> None:
    """Show, per year, whether it is archived and how many events USGS holds. No downloads."""
    con = catalog.connect()
    with USGSClient() as client:
        print(f"{'year':<6}{'archived':<10}{'events':>8}  windows")
        for y in years:
            have = "yes" if catalog.current_files(con, DATASET, "archive", y) else "no"
            windows = split_windows(client, *year_window(y))
            print(f"{y:<6}{have:<10}{sum(w[2] for w in windows):>8,}  {len(windows)}")


def cmd_ingest(years: list[int], refresh: bool) -> int:
    """Fetch, archive and curate the given years; print a summary. Returns an exit code."""
    con = catalog.connect()
    with con:
        catalog.upsert_dataset(con, DATASET)
    gaz = Gazetteer()
    batch_id = f"{DATASET}-{zones.stamp()}"
    started = zones.now_utc()
    results = []
    with USGSClient() as client:
        for y in tqdm(years, desc="USGS", unit="year"):
            try:
                results.append(ingest_year(client, con, gaz, y, batch_id, refresh))
            except requests.RequestException as e:      # network gave up after retries
                results.append({"year": y, "status": "failed", "reason": f"HTTP: {e}"})
            r = results[-1]
            if r["status"] == "failed":
                tqdm.write(f"  {y}: FAILED - {r['reason']}")

    fetched = [r for r in results if r["status"] == "fetched"]
    failed = [r for r in results if r["status"] == "failed"]
    skipped = [r for r in results if r["status"] == "skipped"]
    status = "failed" if failed and not fetched else "partial" if failed else "success"
    with con:
        catalog.record_batch(con, batch_id=batch_id, dataset=DATASET, started_at=started,
                             finished_at=zones.now_utc(), files_fetched=len(fetched),
                             files_skipped=len(skipped), files_failed=len(failed),
                             raw_bytes=sum(r["raw_bytes"] for r in fetched),
                             parameters=json.dumps({"years": years, "refresh": refresh,
                                                    "min_magnitude": C.USGS_MIN_MAGNITUDE}),
                             status=status)
    raw = sum(r["raw_bytes"] for r in fetched)
    cur = sum(r["bytes"] for r in fetched)
    print(f"\n{DATASET}: {len(years)} years | {len(fetched)} fetched | {len(skipped)} skipped | "
          f"{len(failed)} failed | {sum(r['rows'] for r in fetched):,} events | "
          f"{sum(r['rejected'] for r in fetched)} rejected rows")
    if fetched:
        print(f"raw CSV {raw / 1e6:.2f} MB -> curated Parquet {cur / 1e6:.2f} MB "
              f"({raw / max(cur, 1):.1f}x smaller) | batch {batch_id} ({status})")
    return 1 if failed else 0


def cmd_recurate(years: list[int]) -> None:
    """Rebuild curated Parquet + metadata from the archive only (no API calls)."""
    con = catalog.connect()
    gaz = Gazetteer()
    for y in tqdm(years, desc="recurate", unit="year"):
        if catalog.current_files(con, DATASET, "archive", y):
            curate_year(con, gaz, y)
    print("curated zone rebuilt from archive")


def main() -> int:
    """Command-line entry point: plan | ingest | recurate."""
    ap = argparse.ArgumentParser(description="USGS earthquakes -> MiniLake")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("plan", "show counts per year, download nothing"),
                       ("ingest", "fetch, archive, curate and catalogue"),
                       ("recurate", "rebuild curated from archive")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--years", help="e.g. 2023 | 2015-2024 | 2011,2015 (default: all)")
        if name == "ingest":
            p.add_argument("--refresh", action="store_true",
                           help="re-fetch even if archived (old version kept)")
    a = ap.parse_args()
    years = parse_years(a.years)
    if a.cmd == "plan":
        cmd_plan(years)
        return 0
    if a.cmd == "ingest":
        return cmd_ingest(years, a.refresh)
    cmd_recurate(years)
    return 0


if __name__ == "__main__":
    sys.exit(main())
