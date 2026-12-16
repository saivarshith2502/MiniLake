"""World Bank development indicators: the semi-structured source of MiniLake.

Collection follows the pattern of the earlier World Bank notebook:
  1. robots.txt   - fetched and kept as evidence (the API host answers 404 = no robots file).
  2. Validate     - one call per indicator code with source=2; bad codes are reported and skipped
                    (the API answers HTTP 200 with an error message for unknown codes).
  3. Countries    - the country list (region, income group, aggregate flag).
  4. Data         - ONE request per year for ALL indicators together:
                    country/all/indicator/CODE1;CODE2;...?date=YEAR&source=2&per_page=20000
  5. Retries      - a visible loop: 3 attempts, waiting 2 s then 4 s, timeout (15 s, 120 s).

Then the usual MiniLake pipeline: landing -> archive (.json.gz) -> curated Parquet -> catalog.

    World Bank API --fetch--> landing --gzip--> archive --curate--> curated Parquet
                                                    \\                    \\
                                                     +----- metadata ----+--> catalog.sqlite

What makes this source semi-structured (and is handled here):
  * Envelope: every response is [header, records]; header = paging info + `lastupdated`.
  * Nesting: {"indicator": {"id", "value"}, "country": {"id", "value"}, ...}.
  * Gaps: "value": null when nothing is published; empty strings in unit / obs_status.
  * Mixed entities: real countries and aggregates ("World", "South Asia") arrive together;
    aggregates are FLAGGED (is_aggregate), not dropped.
  * countryiso3code is not trusted (empty for some entities); the join key is country.id,
    matched to iso2Code in the country list.

Lake layout:
    archive/worldbank/year=2015/worldbank_2015_p001_<version>.json.gz       data, one year
    archive/worldbank/reference=countries/worldbank_countries_p001_<v>.json.gz
    archive/worldbank/reference=indicators/worldbank_indicator_<CODE>_<v>.json.gz
    archive/worldbank/reference=robots/worldbank_robots_<v>.txt.gz
    curated/worldbank/year=2015/worldbank_2015.parquet       one row per entity, one column per indicator
    curated/worldbank/reference=countries/worldbank_countries.parquet
    curated/worldbank/reference=indicators/worldbank_indicators.parquet   (the data dictionary)

Commands (run from the project root):
    uv run python src/worldbank.py plan                    # robots + validate codes, no data download
    uv run python src/worldbank.py ingest --years 2015     # one year
    uv run python src/worldbank.py ingest                  # all missing years
    uv run python src/worldbank.py ingest --refresh        # new versions, old kept
    uv run python src/worldbank.py recurate                # rebuild curated from archive only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from tqdm import tqdm

import catalog
import config as C
import zones

DATASET = "worldbank"
TRANSFORM_VERSION = "worldbank-curate-2.0"     # bump when curation logic changes
COUNTRIES = ("reference", "countries")
INDICATORS = ("reference", "indicators")
ROBOTS = ("reference", "robots")


class PayloadError(Exception):
    """A downloaded page is unusable (wrong shape, wrong year, unexpected indicator...)."""


class WBApiError(PayloadError):
    """The API answered HTTP 200 with an error message; retrying will not help."""


# ---------------------------------------------------------------------------
# HTTP: one Session, visible retries
# ---------------------------------------------------------------------------
class WorldBankClient:
    """Talks to the World Bank API v2 through one requests.Session.

    The Session keeps the connection open and sends our User-Agent on every
    call. Retries are done by our own loop instead of a hidden urllib3 policy,
    so every failed attempt is printed:

        2015 p1: attempt 1/3 failed (ReadTimeout) - retrying in 2 s

    An API error message (e.g. an unknown indicator code) is never retried.
    """

    def __init__(self):
        """Create the session with our User-Agent."""
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": C.USER_AGENT})
        self._last_call = 0.0

    def __enter__(self) -> "WorldBankClient":
        """Return the client itself for use in a `with` block."""
        return self

    def __exit__(self, *exc) -> None:
        """Close the session's connections when the `with` block ends."""
        self.session.close()

    def _pause(self) -> None:
        """Keep at least WB_DELAY_S seconds between requests."""
        wait = C.WB_DELAY_S - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def raw(self, url: str) -> requests.Response:
        """One plain GET without status checks (used for robots.txt, where 404 is a valid answer)."""
        self._pause()
        return self.session.get(url, timeout=C.WB_TIMEOUT, allow_redirects=True)

    def get(self, path: str, params: dict, label: str) -> tuple[bytes, str, dict, dict, list]:
        """GET <base>/<path>?format=json with up to WB_MAX_ATTEMPTS visible attempts.

        Args:
            path: e.g. 'country/all/indicator/SP.POP.TOTL;NY.GDP.PCAP.CD'.
            params: query parameters (format=json is added).
            label: short name printed with retry messages, e.g. '2015 p1'.

        Returns:
            (raw body bytes, final URL, response headers, page header, records)

        Raises:
            WBApiError: API error message (not retried).
            PayloadError / RequestException: still failing after the last attempt.
        """
        url = f"{C.WB_BASE_URL}/{path}"
        for attempt in range(1, C.WB_MAX_ATTEMPTS + 1):
            self._pause()
            try:
                resp = self.session.get(url, params={**params, "format": "json"},
                                        timeout=C.WB_TIMEOUT)
                resp.raise_for_status()
                header, records = parse_page(resp.content)
                headers = {k: resp.headers.get(k) for k in ("Content-Type", "Last-Modified", "ETag")}
                return resp.content, resp.url, headers, header, records
            except WBApiError:
                raise
            except (requests.RequestException, PayloadError) as exc:
                if attempt == C.WB_MAX_ATTEMPTS:
                    raise
                wait = 2 * attempt
                tqdm.write(f"  {label}: attempt {attempt}/{C.WB_MAX_ATTEMPTS} failed "
                           f"({type(exc).__name__}: {str(exc)[:80]}) - retrying in {wait} s")
                time.sleep(wait)
        raise RuntimeError("unreachable")

    def pages(self, path: str, params: dict, label: str):
        """Yield (page_no, body, url, headers, page_header, records) for every page.

        With per_page=20000 a whole year normally fits in page 1, but the loop
        follows `pages` from the header in case it ever does not.
        """
        params = {**params, "per_page": C.WB_PER_PAGE}
        first = self.get(path, {**params, "page": 1}, f"{label} p1")
        yield (1, *first)
        for page in range(2, int(first[3]["pages"]) + 1):
            yield (page, *self.get(path, {**params, "page": page}, f"{label} p{page}"))


# ---------------------------------------------------------------------------
# Payload checks
# ---------------------------------------------------------------------------
def parse_page(body: bytes) -> tuple[dict, list]:
    """Split a World Bank response into (header, records), or raise.

    Valid:  [{"page": 1, "pages": 1, "per_page": 20000, "total": 6916, ...}, [ {...}, ... ]]
    Error:  [{"message": [{"id": "120", "key": "Invalid value", "value": "..."}]}]  -> WBApiError
    """
    try:
        doc = json.loads(body)
    except json.JSONDecodeError as e:
        raise PayloadError(f"not JSON: {e}") from e
    if not isinstance(doc, list) or not doc or not isinstance(doc[0], dict):
        raise PayloadError("unexpected JSON shape (expected [header, records])")
    if "message" in doc[0]:
        msgs = "; ".join(f"{m.get('key')}: {m.get('value')}" for m in doc[0]["message"])
        raise WBApiError(f"API error: {msgs}")
    header = doc[0]
    for key in ("page", "pages", "total"):
        if key not in header:
            raise PayloadError(f"header missing '{key}'")
    header = {**header, "page": int(header["page"]), "pages": int(header["pages"]),
              "total": int(header["total"])}
    records = doc[1] if len(doc) > 1 and doc[1] is not None else []
    if not isinstance(records, list):
        raise PayloadError("records part is not a list")
    return header, records


def check_year_records(records: list, year: int, codes: set[str]) -> None:
    """Every data record must be for the requested year and one of the requested indicators."""
    for r in records:
        for key in ("indicator", "country", "date", "value"):
            if key not in r:
                raise PayloadError(f"record missing '{key}'")
        if str(r["date"]) != str(year):
            raise PayloadError(f"record for year {r['date']}, expected {year}")
        if (r.get("indicator") or {}).get("id") not in codes:
            raise PayloadError(f"unexpected indicator {(r.get('indicator') or {}).get('id')}")


def flatten_keys(records: list) -> list[tuple]:
    """Schema discovery for nested JSON: dotted key paths with type and null/empty counts.

    {"country": {"id": "IN", "value": "India"}, "value": null}
      -> [("country.id", "str", 0), ("country.value", "str", 0), ("value", "float", 1)]
    Stored in file_columns for archive files, so the catalog shows the raw JSON's shape.
    """
    counts: dict[str, list] = {}

    def walk(obj, prefix):
        for k, v in obj.items():
            key = f"{prefix}{k}"
            if isinstance(v, dict):
                walk(v, key + ".")
            else:
                slot = counts.setdefault(key, [type(v).__name__, 0])
                if v is None or v == "":
                    slot[1] += 1
                elif slot[0] == "NoneType":
                    slot[0] = type(v).__name__

    for r in records:
        walk(r, "")
    return [(k, t, n) for k, (t, n) in counts.items()]


def indicator_set_id(codes) -> str:
    """Short fingerprint of an indicator list; changes whenever the list in config changes."""
    return hashlib.sha1(";".join(sorted(codes)).encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Storing: land -> archive -> register (all-or-nothing per item)
# ---------------------------------------------------------------------------
def store(con, batch_id: str, partition: tuple[str, str], stem: str, ext: str, pages: list,
          tags: list[tuple], year: int | None = None, supersede: str | None = None) -> dict:
    """Land, archive and register one item made of one or more pages, in one transaction.

    Args:
        partition: ('year', '2015') or ('reference', 'countries') ...
        stem: file name stem, e.g. 'worldbank_2015'.
        ext: 'json' or 'txt'.
        pages: list of (body, url, headers, page_header, records); records may be None for text.
        tags: file_tags rows shared by every page (kind, indicator_set, ...).
        year: value for the `year` column (None for reference files).
        supersede: 'year' to retire the year's older versions, 'kind' to retire older
                   files of the same partition with the same kind tag, None for nothing.

    Returns:
        {"raw_bytes": ..., "records": ...}
    """
    version = zones.stamp()
    info = C.DATASETS[DATASET]
    kind = next((v for k, v, _ in tags if k == "kind"), None)
    landed = []
    for i, (body, url, headers, header, records) in enumerate(pages, start=1):
        name = f"{stem}_p{i:03d}_{version}.{ext}" if len(pages) > 1 or ext == "json" else \
               f"{stem}_{version}.{ext}"
        lp, meta = zones.land(DATASET, batch_id, name, body, {
            "source_url": url, "page": i, "response_headers": headers,
            "fetched_at": zones.now_utc(), "version": version})
        landed.append((lp, meta, header or {}, records))

    with con:
        if supersede == "year":
            catalog.supersede(con, DATASET, "archive", year)
        elif supersede == "kind":
            catalog.supersede_partition(con, DATASET, "archive", *partition, kind=kind)
        for lp, meta, header, records in landed:
            dest, meta = zones.archive(lp, meta, f"{partition[0]}={partition[1]}")
            dates = [int(r["date"]) for r in records or [] if str(r.get("date", "")).isdigit()]
            page_tags = tags + [("page", str(meta["page"]), None)]
            if header.get("lastupdated"):
                page_tags.append(("lastupdated", header["lastupdated"], None))
            catalog.register_file(con, record=dict(
                dataset=DATASET, domain=info["domain"], data_class=info["data_class"],
                zone="archive", path=zones.rel(dest), partition_key=partition[0],
                partition_value=partition[1], raw_format=ext, stored_format=f"{ext}.gz",
                year=year, time_min=f"{min(dates)}-01-01T00:00:00" if dates else None,
                time_max=f"{max(dates)}-12-31T23:59:59" if dates else None,
                raw_bytes=meta["raw_bytes"], stored_bytes=meta["archive_bytes"],
                row_count=len(records) if records is not None else None,
                column_count=len(flatten_keys(records[:200])) if records else None,
                sha256=meta["sha256"], version=version, is_current=1, batch_id=batch_id,
                source_url=meta["source_url"], fetched_at=meta["fetched_at"]),
                columns=flatten_keys(records) if records else (), tags=page_tags)
    for lp, *_ in landed:
        zones.clear_landing(lp)
    return {"raw_bytes": sum(m["raw_bytes"] for _, m, _, _ in landed),
            "records": sum(len(r or []) for *_, r in landed)}


def _current_definition(con, code: str):
    """The current archived definition file of one indicator, or None."""
    return con.execute(
        "SELECT f.* FROM files f JOIN file_tags t ON t.file_id = f.file_id "
        "WHERE f.dataset=? AND f.zone='archive' AND f.partition_value='indicators' "
        "AND f.is_current=1 AND t.key='indicator' AND t.value=?", (DATASET, code)).fetchone()


# ---------------------------------------------------------------------------
# Fetch steps
# ---------------------------------------------------------------------------
def fetch_robots(client: WorldBankClient, con, batch_id: str, refresh: bool) -> str:
    """Fetch robots.txt of the API host and keep the response as evidence.

    The API host answers 404 (no robots file); that is recorded, not treated as an
    error. A 404 is not a terms-of-use approval: the licence (CC BY 4.0) is recorded
    in the datasets table separately.
    """
    if catalog.current_partition_files(con, DATASET, "archive", *ROBOTS) and not refresh:
        return "skipped"
    try:
        resp = client.raw(C.WB_ROBOTS_URL)
    except requests.RequestException as e:
        return f"unreachable ({type(e).__name__})"
    store(con, batch_id, ROBOTS, "worldbank_robots", "txt",
          [(resp.content, resp.url, {"Content-Type": resp.headers.get("Content-Type")}, {}, None)],
          [("kind", "robots", None), ("http_status", str(resp.status_code), None)],
          supersede="kind")
    return f"HTTP {resp.status_code}"


def fetch_definitions(client: WorldBankClient, con, batch_id: str, refresh: bool,
                      dry_run: bool = False) -> tuple[list[str], dict]:
    """Validate every configured indicator code (one call each) and archive its definition.

    Returns:
        (valid codes in config order, {invalid code: reason})
    """
    valid, invalid = [], {}
    for code in tqdm(C.WB_INDICATORS, desc="validate", unit="code", leave=False):
        if _current_definition(con, code) and not refresh and not dry_run:
            valid.append(code)
            continue
        try:
            body, url, headers, header, recs = client.get(
                f"indicator/{code}", {"source": C.WB_SOURCE_ID}, code)
            if not recs:
                raise WBApiError("not found in source 2 (empty response)")
        except (PayloadError, requests.RequestException) as e:
            invalid[code] = str(e)[:120]
            continue
        valid.append(code)
        if not dry_run:
            # Retire this indicator's older definition (same transaction as the new one:
            # if storing fails, the retirement is rolled back too).
            con.execute("UPDATE files SET is_current = 0 WHERE file_id IN (SELECT f.file_id "
                        "FROM files f JOIN file_tags t ON t.file_id = f.file_id "
                        "WHERE f.dataset=? AND f.partition_value='indicators' "
                        "AND t.key='indicator' AND t.value=?)", (DATASET, code))
            store(con, batch_id, INDICATORS, f"worldbank_indicator_{code}", "json",
                  [(body, url, headers, header, recs)],
                  [("kind", "definition", None), ("indicator", code, None),
                   ("theme", C.WB_INDICATORS[code][2], None)])
    return valid, invalid


def fetch_countries(client: WorldBankClient, con, batch_id: str, refresh: bool) -> str:
    """Fetch the country/aggregate list (region, income group, capital, lat/lon)."""
    if catalog.current_partition_files(con, DATASET, "archive", *COUNTRIES) and not refresh:
        return "skipped"
    pages = [p[1:] for p in client.pages("country", {}, "countries")]
    store(con, batch_id, COUNTRIES, "worldbank_countries", "json", pages,
          [("kind", "reference", None)], supersede="kind")
    return "fetched"


def fetch_year(client: WorldBankClient, con, batch_id: str, year: int, codes: list[str],
               refresh: bool) -> dict:
    """Fetch every valid indicator for one year in a single request (all pages), then store.

    Skips the year if a current archive exists for the SAME indicator list. If the
    list in config changed since, the year is re-fetched and the old version kept.
    """
    set_id = indicator_set_id(codes)
    current = catalog.current_files(con, DATASET, "archive", year)
    if current and not refresh:
        tags = con.execute(f"SELECT value FROM file_tags WHERE key='indicator_set' AND file_id IN "
                           f"({','.join('?' * len(current))})",
                           [f["file_id"] for f in current]).fetchall()
        if tags and all(t["value"] == set_id for t in tags):
            return {"year": year, "status": "skipped"}
    try:
        pages = [p[1:] for p in client.pages(f"country/all/indicator/{';'.join(codes)}",
                                             {"date": str(year), "source": C.WB_SOURCE_ID},
                                             str(year))]
        got = sum(len(p[4]) for p in pages)
        if got != pages[0][3]["total"]:
            raise PayloadError(f"pages hold {got} records, header promised {pages[0][3]['total']}")
        if got == 0:
            raise PayloadError("no records for this year")
        for p in pages:
            check_year_records(p[4], year, set(codes))
    except (PayloadError, requests.RequestException) as e:
        return {"year": year, "status": "failed", "reason": f"{type(e).__name__}: {str(e)[:120]}"}
    result = store(con, batch_id, ("year", str(year)), f"worldbank_{year}", "json", pages,
                   [("kind", "data", None), ("indicator_set", set_id, None),
                    ("indicators", str(len(codes)), None)], year=year, supersede="year")
    return {"year": year, "status": "fetched", **result}


# ---------------------------------------------------------------------------
# Curation: archive -> tidy tables -> one wide Parquet per year
# ---------------------------------------------------------------------------
def _records(files) -> list:
    """All records from a list of archived JSON page files (catalog rows)."""
    out = []
    for f in files:
        out += parse_page(zones.read_archived(zones.lake_path(f["path"])))[1]
    return out


def load_countries(con) -> tuple[pd.DataFrame, list]:
    """Flatten the archived country list: one row per country/aggregate.

    region.value -> region, incomeLevel.value -> income_group; an entity whose
    region is "Aggregates" ("World", "South Asia") gets is_aggregate = True.
    """
    files = catalog.current_partition_files(con, DATASET, "archive", *COUNTRIES)
    if not files:
        raise FileNotFoundError("country list not archived; run ingest first")
    c = pd.json_normalize(_records(files))
    df = pd.DataFrame({
        "country_iso3": c["id"], "country_iso2": c["iso2Code"], "country_name": c["name"],
        "region": c["region.value"].str.strip(), "income_group": c["incomeLevel.value"].str.strip(),
        "lending_type": c["lendingType.value"].str.strip(),
        "capital_city": c["capitalCity"].replace("", None),
        "longitude": pd.to_numeric(c["longitude"], errors="coerce"),
        "latitude": pd.to_numeric(c["latitude"], errors="coerce")})
    df["is_aggregate"] = df["region"].eq("Aggregates")
    # The lake-wide join key is the ISO2 country code (same as USGS); aggregates have none.
    df["country_code"] = df["country_iso2"].where(~df["is_aggregate"])
    return df.drop_duplicates("country_iso2"), files


def load_definitions(con) -> tuple[pd.DataFrame, list]:
    """The indicator data dictionary: one row per valid indicator, from archived definitions."""
    rows, files = [], []
    for code, (column, desc, theme) in C.WB_INDICATORS.items():
        f = _current_definition(con, code)
        if f is None:
            continue
        files.append(f)
        d = _records([f])[0]
        rows.append({"indicator_code": code, "column": column, "theme": theme,
                     "description": desc, "wb_name": d.get("name"),
                     "unit": d.get("unit") or None,
                     "source": (d.get("source") or {}).get("value"),
                     "organization": d.get("sourceOrganization"),
                     "definition": d.get("sourceNote"),
                     "topics": "; ".join(t.get("value", "").strip() for t in d.get("topics") or [])})
    return pd.DataFrame(rows), files


def write_parquet(df: pd.DataFrame, path) -> pa.Table:
    """Write a DataFrame as zstd Parquet via a temp file (no half-written files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression=C.PARQUET_COMPRESSION,
                   compression_level=C.PARQUET_COMPRESSION_LEVEL)
    tmp.replace(path)
    return table


def _describe(table: pa.Table) -> list[tuple]:
    """file_columns rows (name, arrow type, null count)."""
    return [(f.name, str(f.type), table.column(f.name).null_count) for f in table.schema]


def _stats(df: pd.DataFrame, cols) -> list[tuple]:
    """file_stats rows (column, min, max, None, None, nulls) for numeric columns."""
    out = []
    for c in cols:
        s = df[c]
        empty = s.isna().all()
        out.append((c, None if empty else float(s.min()), None if empty else float(s.max()),
                    None, None, int(s.isna().sum())))
    return out


def _register_reference(con, df, out, table, sources, partition, title, body, tags, places=()):
    """Register a curated reference file (countries / indicator dictionary)."""
    info = C.DATASETS[DATASET]
    fid = catalog.register_file(con, record=dict(
        dataset=DATASET, domain=info["domain"], data_class=info["data_class"], zone="curated",
        path=zones.rel(out), partition_key=partition[0], partition_value=partition[1],
        raw_format="json", stored_format="parquet",
        raw_bytes=sum(f["raw_bytes"] for f in sources), stored_bytes=out.stat().st_size,
        row_count=len(df), column_count=table.num_columns, rejected_rows=0,
        version=TRANSFORM_VERSION, is_current=1, batch_id=sources[0]["batch_id"],
        source_url=sources[0]["source_url"], fetched_at=max(f["fetched_at"] for f in sources)),
        columns=_describe(table), tags=tags, places=places)
    catalog.add_lineage(con, fid, [f["file_id"] for f in sources], "worldbank.curate",
                        TRANSFORM_VERSION)
    catalog.index_for_search(con, fid, DATASET, title, body)


def curate(con, years: list[int] | None = None) -> dict:
    """Rebuild curated World Bank files from the archive only (no API calls).

    Per year: flatten records -> long (entity, indicator, value) -> reject bad rows
    -> wide (one column per indicator, named from config) -> attach country name,
    ISO codes, region, income group, is_aggregate -> write Parquet -> register with
    coverage per indicator, value ranges, regions, income groups and places.
    """
    countries, country_files = load_countries(con)
    dictionary, def_files = load_definitions(con)
    # Only indicators that validated (have an archived definition) become columns;
    # a code the API rejected must not leave an empty column behind.
    valid = set(dictionary["indicator_code"]) if len(dictionary) else set()
    col_by_code = {c: v[0] for c, v in C.WB_INDICATORS.items() if c in valid}

    with con:
        out = C.CURATED / DATASET / "reference=countries" / "worldbank_countries.parquet"
        t = write_parquet(countries, out)
        real = countries[~countries["is_aggregate"]]
        _register_reference(
            con, countries, out, t, country_files, COUNTRIES, "World Bank country list",
            " ".join(real["country_name"].dropna()),
            [("kind", "reference", None)]
            + [("region", k, int(v)) for k, v in real["region"].value_counts().items()]
            + [("income_group", k, int(v)) for k, v in real["income_group"].value_counts().items()],
            [(r.country_code, r.country_name, 1, "worldbank_iso") for r in real.itertuples()
             if r.country_code])
        if len(dictionary):
            out = C.CURATED / DATASET / "reference=indicators" / "worldbank_indicators.parquet"
            t = write_parquet(dictionary, out)
            _register_reference(
                con, dictionary, out, t, def_files, INDICATORS, "World Bank indicator dictionary",
                " ".join(dictionary["wb_name"].fillna("") + " " + dictionary["theme"]),
                [("kind", "dictionary", None)]
                + [("theme", k, int(v)) for k, v in dictionary["theme"].value_counts().items()])

    years = years or list(range(C.WB_FIRST_YEAR, C.WB_LAST_YEAR + 1))
    known = set(countries["country_iso2"])
    info = C.DATASETS[DATASET]
    done, rows, rejected, out_bytes = 0, 0, 0, 0
    for year in years:
        files = catalog.current_files(con, DATASET, "archive", year)
        if not files:
            continue
        raw = pd.json_normalize(_records(files))
        long = pd.DataFrame({"country_iso2": raw["country.id"], "code": raw["indicator.id"],
                             "year": pd.to_numeric(raw["date"], errors="coerce"),
                             "value": pd.to_numeric(raw["value"], errors="coerce")})
        reason = pd.Series(pd.NA, index=long.index, dtype="object")
        for mask, why in [(~long["country_iso2"].isin(known), "entity not in country list"),
                          (~long["code"].isin(col_by_code), "indicator not in config"),
                          (long["year"] != year, "wrong year")]:
            reason = reason.mask(mask.fillna(True) & reason.isna(), why)
        bad = reason.notna()
        if bad.any():
            write_parquet(long[bad].assign(reason=reason[bad]),
                          C.REJECTS / DATASET / f"year={year}" / f"{DATASET}_{year}_rejects.parquet")
        long = long[~bad].copy()
        long["column"] = long["code"].map(col_by_code)
        wide = (long.pivot_table(index="country_iso2", columns="column", values="value",
                                 aggfunc="first", dropna=False)
                    .reindex(columns=list(col_by_code.values())).reset_index())
        wide.columns.name = None
        wide = wide.merge(countries, on="country_iso2", how="left")
        wide["year"] = year
        meta_cols = ["country_name", "country_code", "country_iso2", "country_iso3", "region",
                     "income_group", "is_aggregate", "year"]
        ind_cols = list(col_by_code.values())
        wide = wide[meta_cols + ind_cols].sort_values("country_name", ignore_index=True)

        out = C.CURATED / DATASET / f"year={year}" / f"{DATASET}_{year}.parquet"
        table = write_parquet(wide, out)
        real = wide[~wide["is_aggregate"]]
        coverage = [("coverage", col, round(100 * real[col].notna().mean())) for col in ind_cols]
        with con:
            fid = catalog.register_file(con, record=dict(
                dataset=DATASET, domain=info["domain"], data_class=info["data_class"],
                zone="curated", path=zones.rel(out), partition_key="year",
                partition_value=str(year), raw_format="json", stored_format="parquet",
                year=year, time_min=f"{year}-01-01T00:00:00", time_max=f"{year}-12-31T23:59:59",
                raw_bytes=sum(f["raw_bytes"] for f in files), stored_bytes=out.stat().st_size,
                row_count=len(wide), column_count=table.num_columns, rejected_rows=int(bad.sum()),
                version=TRANSFORM_VERSION, is_current=1, batch_id=files[0]["batch_id"],
                source_url=files[0]["source_url"], fetched_at=files[0]["fetched_at"]),
                columns=_describe(table), stats=_stats(wide, ind_cols),
                tags=[("kind", "indicators", None)] + coverage
                     + [("region", k, int(v)) for k, v in real["region"].value_counts().items()]
                     + [("income_group", k, int(v))
                        for k, v in real["income_group"].value_counts().items()],
                places=[(r.country_code, r.country_name, 1, "worldbank_iso")
                        for r in real.itertuples() if r.country_code])
            catalog.add_lineage(con, fid, [f["file_id"] for f in [*files, *country_files,
                                                                  *def_files]],
                                "worldbank.curate", TRANSFORM_VERSION)
            catalog.index_for_search(
                con, fid, DATASET, f"World Bank development indicators {year}",
                f"{info['description']} {year} "
                + " ".join(f"{v[1]} {v[2]}" for v in C.WB_INDICATORS.values()) + " "
                + " ".join(sorted(set(real["region"].dropna()) | set(real["income_group"].dropna()))))
        done += 1
        rows += len(wide)
        rejected += int(bad.sum())
        out_bytes += out.stat().st_size
    return {"years": done, "rows": rows, "rejected": rejected, "bytes": out_bytes}


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def parse_years(spec: str | None) -> list[int]:
    """'2015' -> [2015]; '2015-2017' -> [2015, 2016, 2017]; '2011,2015' -> [2011, 2015]."""
    if not spec:
        return list(range(C.WB_FIRST_YEAR, C.WB_LAST_YEAR + 1))
    years: list[int] = []
    for chunk in spec.split(","):
        if "-" in chunk:
            a, b = (int(x) for x in chunk.split("-"))
            years += list(range(a, b + 1))
        else:
            years.append(int(chunk))
    return years


def cmd_plan(years: list[int]) -> int:
    """robots.txt status, indicator validation and per-year archive status. No data download."""
    con = catalog.connect()
    with WorldBankClient() as client:
        r = client.raw(C.WB_ROBOTS_URL)
        print(f"robots.txt: HTTP {r.status_code} ({'no robots file' if r.status_code == 404 else 'see archive'})")
        valid, invalid = fetch_definitions(client, con, "plan", refresh=False, dry_run=True)
    print(f"\nindicators: {len(valid)} valid of {len(C.WB_INDICATORS)}")
    for code, why in invalid.items():
        print(f"  INVALID {code}: {why}")
    set_id = indicator_set_id(valid)
    print(f"\n{'year':<6}archived")
    for y in years:
        cur = catalog.current_files(con, DATASET, "archive", y)
        tags = {t["value"] for t in con.execute(
            "SELECT value FROM file_tags WHERE key='indicator_set' AND file_id IN "
            f"({','.join('?' * len(cur)) or 'NULL'})", [f["file_id"] for f in cur])}
        state = "no" if not cur else "yes" if tags == {set_id} else "yes (indicator list changed: will re-fetch)"
        print(f"{y:<6}{state}")
    return 1 if invalid else 0


def cmd_ingest(years: list[int], refresh: bool) -> int:
    """robots -> validate codes -> countries -> one request per year -> curate. Returns exit code."""
    con = catalog.connect()
    with con:
        catalog.upsert_dataset(con, DATASET)
    batch_id = f"{DATASET}-{zones.stamp()}"
    started = zones.now_utc()
    with WorldBankClient() as client:
        robots = fetch_robots(client, con, batch_id, refresh)
        valid, invalid = fetch_definitions(client, con, batch_id, refresh)
        print(f"robots.txt: {robots} | indicators valid: {len(valid)}/{len(C.WB_INDICATORS)}")
        for code, why in invalid.items():
            print(f"  skipping {code}: {why}")
        if not valid:
            print("no valid indicators - nothing to fetch")
            return 1
        countries = fetch_countries(client, con, batch_id, refresh)
        results = []
        bar = tqdm(years, desc="World Bank", unit="year")
        for y in bar:
            bar.set_postfix_str(str(y))
            results.append(fetch_year(client, con, batch_id, y, valid, refresh))
            if results[-1]["status"] == "failed":
                tqdm.write(f"  {y}: FAILED - {results[-1]['reason']}")

    fetched = [r for r in results if r["status"] == "fetched"]
    failed = [r for r in results if r["status"] == "failed"]
    skipped = [r for r in results if r["status"] == "skipped"]
    cur = curate(con, [r["year"] for r in fetched]) if fetched else None
    raw = sum(r["raw_bytes"] for r in fetched)
    status = "failed" if failed and not fetched else "partial" if failed or invalid else "success"
    with con:
        catalog.record_batch(con, batch_id=batch_id, dataset=DATASET, started_at=started,
                             finished_at=zones.now_utc(), files_fetched=len(fetched),
                             files_skipped=len(skipped), files_failed=len(failed), raw_bytes=raw,
                             parameters=json.dumps({"years": years, "refresh": refresh,
                                                    "indicators": valid,
                                                    "invalid": sorted(invalid),
                                                    "source": C.WB_SOURCE_ID}),
                             status=status)
    print(f"\n{DATASET}: {len(years)} years | {len(fetched)} fetched | {len(skipped)} skipped | "
          f"{len(failed)} failed | {sum(r['records'] for r in fetched):,} records | "
          f"countries {countries}")
    if cur:
        print(f"raw JSON {raw / 1e6:.2f} MB -> curated Parquet {cur['bytes'] / 1e6:.2f} MB "
              f"({raw / max(cur['bytes'], 1):.1f}x smaller) | {cur['rejected']} rejected rows | "
              f"batch {batch_id} ({status})")
    if failed:
        print("rerun the same command to retry the failed years (finished years are skipped)")
    return 1 if failed else 0


def cmd_recurate(years: list[int]) -> None:
    """Rebuild curated World Bank files from the archive only."""
    con = catalog.connect()
    r = curate(con, years)
    print(f"curated rebuilt from archive: {r['years']} year files, {r['rows']:,} entity-years")


def main() -> int:
    """Command-line entry point: plan | ingest | recurate."""
    ap = argparse.ArgumentParser(description="World Bank indicators -> MiniLake")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("plan", "robots + validate codes + archive status, no data download"),
                       ("ingest", "fetch, archive, curate and catalogue"),
                       ("recurate", "rebuild curated from archive")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--years", help="e.g. 2015 | 2005-2024 | 2011,2015 (default: all)")
        if name == "ingest":
            p.add_argument("--refresh", action="store_true",
                           help="re-fetch even if archived (old versions kept)")
    a = ap.parse_args()
    years = parse_years(a.years)
    if a.cmd == "plan":
        return cmd_plan(years)
    if a.cmd == "ingest":
        return cmd_ingest(years, a.refresh)
    cmd_recurate(years)
    return 0


if __name__ == "__main__":
    sys.exit(main())