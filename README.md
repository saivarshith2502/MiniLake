# MiniLake

A small, multi-source **data lake** with a **SQLite metadata catalog** and **plain-English query retrieval**.

MiniLake ingests three kinds of data through one framework, keeps every raw file, converts it to
efficient query formats, and records rich metadata about every file. The project's question is:

> **How much search work does a metadata catalog save, across structured, semi-structured and unstructured data?**

| Data type | Source | Raw format | What MiniLake does with it |
|---|---|---|---|
| Structured | USGS earthquake catalog (M5+, 2005–2024) | CSV | typing, validation, enrichment (country, H3 cell, magnitude band) |
| Semi-structured | World Bank Indicators API (10 indicators) | paginated, nested JSON | flattening, aggregate vs country handling, coverage tracking |
| Unstructured | Wikipedia "List of earthquakes in YYYY" (2005–2024) | HTML | cleaning to Markdown, NLP metadata (places, organisations, keywords) |

---

## Architecture

```
            API (USGS / World Bank / Wikipedia)
                         │  fetch: one requests.Session, retries, polite delays
                         ▼
   lake/landing/      temporary drop zone (exact bytes + .meta.json)
                         │  checksum-verified copy
                         ▼
   lake/archive/      raw files, gzip-compressed, never edited, versioned on re-fetch
                         │  curate (rebuildable from the archive at any time)
                         ▼
   lake/curated/      typed / cleaned Parquet (+ Markdown for text), zstd-compressed
                         │
                         ▼
   lake/catalog.sqlite   metadata for every file  ──►  queries.py (English questions)
```

**Data-lake rules followed**
- Write once: archive files are never modified; a re-fetch is stored as a new version and the catalog marks which is current.
- Partitions use `key=value` folders (`year=2023/`), the convention Hive, Spark and DuckDB understand.
- Every file in archive and curated has a catalog row (Layer 1 + Layer 2 metadata, lineage).
- Re-runs are safe: finished work is skipped; failures never leave half-written files.

## Metadata catalog (SQLite)

| Layer | Tables | Examples |
|---|---|---|
| Inventory (every file) | `datasets`, `files`, `batches`, `lineage` | data class, domain, format, year, time range, raw vs stored bytes, sha256, source URL, version |
| Inside each file | `file_columns`, `file_stats`, `file_tags`, `file_places` | schema per file, min/max per column, magnitude bands, H3 cells, ISO country codes (+ how each was found) |
| Text | `documents`, `doc_keywords` | section/list/table counts, spaCy places and organisations, TF-IDF keywords |
| Search | `catalog_search` (FTS5) | full-text index over titles, cleaned text and place names |

Indexes cover the common filters (dataset + zone + year, time range, country, value ranges), so lookups are
`SEARCH … USING INDEX`, not full scans.

## English-query retrieval

`queries.py` turns a question into filters, answers it through the catalog, and can compare against answering
without it:

```
uv run python src/queries.py ask "M7+ earthquakes in Japan since 2010"
uv run python src/queries.py ask "wikipedia pages about Nepal mentioning landslide" --compare
uv run python src/queries.py parse "shallow major quakes near Chile before 2012"
uv run python src/queries.py run all --compare
uv run python src/queries.py inventory
```

Extracted from the question: years and ranges, magnitude (`M7+`, `major`), depth (`shallow`), countries
(names, demonyms, regions; cities via spaCy), World Bank income groups and regions (turned into country lists),
indicators, aggregates (`average magnitude`) and leftover keywords for full-text search.

Three tiers per question:
- **C – catalog**: metadata picks the files that can match; DuckDB reads only those.
- **B – curated scan**: every Parquet file (Parquet's own min/max stats still help).
- **A – raw archive**: decompress and parse every raw file; NLP re-run on every page.

## Results so far (real data)

| Question | Tier C | Tier B | Tier A | Answers agree |
|---|---|---|---|---|
| M6+ earthquakes near Japan, 2023 | 1 file, 3.6 ms | 20 files, 4.0 ms | 20 files, 2,091 ms | ✅ (11 events) |
| Wikipedia pages about Nepal mentioning "landslide" | 0 files, 1.9 ms | 20 files, 2,420 ms | 20 files, 16,626 ms | ✅ |

- Curation is the biggest win for structured data (raw CSV → Parquet: ~500× faster); the catalog then cuts files
  touched from 20 to 1, but adds little time at this small size.
- For unstructured data the catalog wins by orders of magnitude (~8,700× vs raw), because manual search must
  recompute the metadata (spaCy) on every page.
- USGS: 37,145 events; raw CSV 6.55 MB → curated Parquet 2.26 MB (with 5 added enrichment columns).
  Country resolution: 78.8 % from place text, 10.5 % from known seismic regions, 0.7 % from the nearest city,
  9.9 % left unresolved on purpose (mostly mid-ocean ridges).

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```powershell
git clone https://github.com/saivarshith2502/MiniLake.git
cd MiniLake
uv sync
uv run python src/sanity_check.py --network
```

Wikimedia requires a real contact in the User-Agent. Set it before fetching:

```powershell
$env:MINILAKE_CONTACT = "your.email@example.com"
```

## Run order

```powershell
uv run python src/usgs.py plan
uv run python src/usgs.py ingest              # 20 yearly CSVs
uv run python src/wiki.py plan
uv run python src/wiki.py ingest              # 20 yearly pages
uv run python src/worldbank.py plan
uv run python src/worldbank.py ingest         # see Known issues
uv run python src/catalog.py summary
uv run python src/queries.py run all --compare
```

Each `ingest` can be re-run safely; `recurate` rebuilds curated files from the archive without re-downloading.

## Project layout

```
src/
├── config.py        paths, sources, limits, hardcoded dataset metadata
├── zones.py         landing -> archive (gzip, checksums, versions)
├── catalog.py       SQLite catalog schema, find / search / summary
├── usgs.py          structured source (CSV)
├── worldbank.py     semi-structured source (JSON)
├── wiki.py          unstructured source (HTML -> Markdown + NLP)
├── queries.py       English-query retrieval, tiers A / B / C
└── sanity_check.py  environment check
lake/                created on first run (not in git)
```

## Known issues and cleanup still required

This is a working prototype; a few things need cleaning up:

- **World Bank ingestion is incomplete.** The API intermittently stalls on some requests, so only part of
  2005–2024 is in the lake and the curated country reference is missing. Until it is finished, questions using
  income groups or regions (e.g. "low income countries") are skipped. Planned fixes: shorter timeouts with more
  retries, parallel downloads, or importing previously saved API responses as a file drop.
- **Old World Bank versions.** Years fetched with an earlier 26-indicator list are kept as superseded versions;
  they can be pruned once the 10-indicator run is complete.
- **Noisy TF-IDF keywords** on Wikipedia pages (Roman-numeral intensities like `vii`, compass words like
  `southwest`, intensity words like `weak`, `light`). Needs a domain stop-word list and a `recurate`.
- **Snippets print raw line breaks** (`\n`) in `queries.py` output; a display fix is pending.
- **spaCy small model errors**: some cities are tagged as organisations (partly corrected by re-checking against
  the gazetteer); island groups and ocean regions without a country stay unresolved.
- **Wikipedia tables are not extracted** (`WIKI_EXTRACT_TABLES = False`); the code to read them into a structured
  `wiki_events` dataset exists but is switched off.
- **Wikipedia robots.txt** may disallow the `/w/` path used by the REST API; API access follows Wikimedia's
  API and User-Agent policy instead, and the robots result is recorded in the catalog.
- **Repository tidying**: `src/__init__.py` is a leftover from `uv init`; `requirements.txt` duplicates
  `pyproject.toml`; there are no automated tests yet.
- **Benchmark script** (`bench.py`: repeated runs, results CSV, charts, synthetic scaling) is not written yet.

## Data sources and licences

- USGS Earthquake Catalog: public domain (U.S. Government work).
- World Bank World Development Indicators: CC BY 4.0.
- Wikipedia: CC BY-SA 4.0. Cleaned text in the curated zone is derived from Wikipedia and keeps that licence.

Downloaded data is not committed; run the ingest commands to rebuild the lake locally.
