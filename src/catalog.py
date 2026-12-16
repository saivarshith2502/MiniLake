"""The MiniLake metadata catalog (SQLite).

One small database that describes every file in the lake, so questions like
"which files hold earthquakes from 2023 in Japan?" are answered here, without
opening any data file.

Layer 1 (every file has it)  -> columns of the `files` table
Layer 2 (source-specific)    -> file_columns, file_stats, file_tags, file_places
Text (unstructured sources)  -> documents, doc_keywords, file_tables (filled later)
Search                       -> catalog_search (SQLite FTS5 full-text index)

Run directly for a quick look:
    uv run python src/catalog.py summary
    uv run python src/catalog.py find --dataset earthquakes --year 2023
    uv run python src/catalog.py find --country JP --stat mag 7 10
    uv run python src/catalog.py search japan
"""
import argparse
import hashlib
import sqlite3

import config as C

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset TEXT PRIMARY KEY, data_class TEXT, domain TEXT, source TEXT, source_url TEXT,
    raw_format TEXT, curated_format TEXT, licence TEXT, description TEXT);

CREATE TABLE IF NOT EXISTS batches (
    batch_id TEXT PRIMARY KEY, dataset TEXT, started_at TEXT, finished_at TEXT,
    files_fetched INTEGER, files_skipped INTEGER, files_failed INTEGER,
    raw_bytes INTEGER, parameters TEXT, status TEXT);

CREATE TABLE IF NOT EXISTS files (
    file_id TEXT PRIMARY KEY,
    dataset TEXT, domain TEXT, data_class TEXT, zone TEXT, path TEXT,
    partition_key TEXT, partition_value TEXT,
    raw_format TEXT, stored_format TEXT,
    year INTEGER, time_min TEXT, time_max TEXT,
    raw_bytes INTEGER, stored_bytes INTEGER, row_count INTEGER, column_count INTEGER,
    rejected_rows INTEGER, sha256 TEXT,
    version TEXT, is_current INTEGER DEFAULT 1,
    batch_id TEXT, source_url TEXT, fetched_at TEXT,
    registered_at TEXT DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ','now')));

CREATE TABLE IF NOT EXISTS lineage (
    curated_file_id TEXT, archive_file_id TEXT, transform TEXT, transform_version TEXT);

CREATE TABLE IF NOT EXISTS file_columns (
    file_id TEXT, column_name TEXT, column_type TEXT, null_count INTEGER);

CREATE TABLE IF NOT EXISTS file_stats (
    file_id TEXT, column_name TEXT,
    min_num REAL, max_num REAL,          -- numeric columns
    min_text TEXT, max_text TEXT,        -- time columns (ISO strings sort correctly)
    null_count INTEGER);

CREATE TABLE IF NOT EXISTS file_tags (
    file_id TEXT, key TEXT, value TEXT, count INTEGER);

CREATE TABLE IF NOT EXISTS file_places (
    file_id TEXT, country_code TEXT, country_name TEXT, event_count INTEGER, method TEXT);

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, file_id TEXT, title TEXT, year INTEGER, event_date TEXT,
    event_date_method TEXT, magnitude REAL, magnitude_method TEXT,
    word_count INTEGER, section_count INTEGER, list_count INTEGER);

CREATE TABLE IF NOT EXISTS doc_keywords (doc_id TEXT, term TEXT, score REAL, rank INTEGER);

CREATE TABLE IF NOT EXISTS file_tables (
    file_id TEXT, table_index INTEGER, section_heading TEXT, row_count INTEGER,
    column_count INTEGER, column_names TEXT, curated_path TEXT);

CREATE INDEX IF NOT EXISTS idx_files_lookup  ON files(dataset, zone, year);
CREATE INDEX IF NOT EXISTS idx_files_domain  ON files(domain, zone);
CREATE INDEX IF NOT EXISTS idx_files_time    ON files(time_min, time_max);
CREATE INDEX IF NOT EXISTS idx_tags          ON file_tags(key, value, file_id);
CREATE INDEX IF NOT EXISTS idx_stats         ON file_stats(column_name, max_num, min_num, file_id);
CREATE INDEX IF NOT EXISTS idx_places        ON file_places(country_code, file_id);
CREATE INDEX IF NOT EXISTS idx_columns       ON file_columns(column_name, file_id);
CREATE INDEX IF NOT EXISTS idx_lineage       ON lineage(curated_file_id);
CREATE INDEX IF NOT EXISTS idx_keywords      ON doc_keywords(term, doc_id);
"""

# FTS5 is SQLite's full-text search engine. It ships with almost every Python
# build; if yours lacks it, the catalog still works and only `search` is off.
FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS catalog_search
USING fts5(file_id UNINDEXED, dataset UNINDEXED, title, body);
"""

CHILD_TABLES = ("file_columns", "file_stats", "file_tags", "file_places")


def connect() -> sqlite3.Connection:
    """Open (and if needed create) the catalog database with all tables and indexes.

    Rows come back as sqlite3.Row, so columns can be read by name: row["path"].
    """
    C.LAKE.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(C.CATALOG_DB)
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    try:
        con.executescript(FTS_SCHEMA)
    except sqlite3.OperationalError:
        print("note: this SQLite build has no FTS5; full-text `search` is disabled")
    return con


def has_fts(con: sqlite3.Connection) -> bool:
    """True if the full-text search table exists in this catalog."""
    row = con.execute("SELECT 1 FROM sqlite_master WHERE name = 'catalog_search'").fetchone()
    return row is not None


def file_id_for(zone: str, path: str) -> str:
    """Stable id for a file: the same zone + path always gives the same id."""
    return hashlib.sha1(f"{zone}|{path}".encode()).hexdigest()[:16]


def upsert_dataset(con: sqlite3.Connection, dataset: str) -> None:
    """Write the hardcoded dataset-level metadata from config.DATASETS."""
    d = C.DATASETS[dataset]
    con.execute(
        "INSERT OR REPLACE INTO datasets VALUES (?,?,?,?,?,?,?,?,?)",
        (dataset, d["data_class"], d["domain"], d["source"], d["source_url"],
         d["raw_format"], d["curated_format"], d["licence"], d["description"]))


def record_batch(con: sqlite3.Connection, **batch) -> None:
    """Insert or update one ingestion-run row in `batches` (keyword arguments = columns)."""
    cols = ", ".join(batch)
    marks = ", ".join("?" * len(batch))
    con.execute(f"INSERT OR REPLACE INTO batches ({cols}) VALUES ({marks})", tuple(batch.values()))


def register_file(con: sqlite3.Connection, record: dict, columns=(), stats=(), tags=(),
                  places=()) -> str:
    """Register one file with all its metadata, replacing any older record of the same file.

    Call inside `with con:` so the file row and its children are written all-or-nothing.

    Args:
        record: Layer-1 columns for the `files` table (must include zone and path).
        columns: iterable of (column_name, column_type, null_count).
        stats: iterable of (column_name, min_num, max_num, min_text, max_text, null_count).
        tags: iterable of (key, value, count).
        places: iterable of (country_code, country_name, event_count, method).

    Returns:
        The file_id.
    """
    file_id = record.get("file_id") or file_id_for(record["zone"], record["path"])
    record = {**record, "file_id": file_id}
    for table in (*CHILD_TABLES, "files"):
        con.execute(f"DELETE FROM {table} WHERE file_id = ?", (file_id,))
    cols = ", ".join(record)
    con.execute(f"INSERT INTO files ({cols}) VALUES ({', '.join('?' * len(record))})",
                tuple(record.values()))
    con.executemany("INSERT INTO file_columns VALUES (?,?,?,?)", [(file_id, *c) for c in columns])
    con.executemany("INSERT INTO file_stats VALUES (?,?,?,?,?,?,?)", [(file_id, *s) for s in stats])
    con.executemany("INSERT INTO file_tags VALUES (?,?,?,?)", [(file_id, *t) for t in tags])
    con.executemany("INSERT INTO file_places VALUES (?,?,?,?,?)", [(file_id, *p) for p in places])
    return file_id


def supersede(con: sqlite3.Connection, dataset: str, zone: str, year: int) -> None:
    """Mark existing files of a dataset/zone/year as old versions (is_current = 0).

    Used when a year is re-fetched: the old archive file stays on disk and in the
    catalog as history, but queries only pick up the current version.
    """
    con.execute("UPDATE files SET is_current = 0 WHERE dataset=? AND zone=? AND year=?",
                (dataset, zone, year))


def current_files(con: sqlite3.Connection, dataset: str, zone: str, year: int) -> list[sqlite3.Row]:
    """Current-version files of one dataset/zone/year (usually exactly one)."""
    return con.execute(
        "SELECT * FROM files WHERE dataset=? AND zone=? AND year=? AND is_current=1 ORDER BY path",
        (dataset, zone, year)).fetchall()


def current_partition_files(con: sqlite3.Connection, dataset: str, zone: str, key: str,
                            value: str, kind: str | None = None) -> list[sqlite3.Row]:
    """Current-version files of one partition, e.g. key='indicator', value='SP.POP.TOTL'.

    Used by sources whose raw files are not split by year (World Bank: one
    partition per indicator). `kind` optionally filters on the 'kind' tag
    ('data', 'definition', ...).
    """
    sql = ("SELECT f.* FROM files f WHERE f.dataset=? AND f.zone=? AND f.partition_key=? "
           "AND f.partition_value=? AND f.is_current=1")
    args = [dataset, zone, key, value]
    if kind:
        sql += (" AND f.file_id IN (SELECT file_id FROM file_tags "
                "WHERE key='kind' AND value=?)")
        args.append(kind)
    return con.execute(sql + " ORDER BY f.path", args).fetchall()


def supersede_partition(con: sqlite3.Connection, dataset: str, zone: str, key: str,
                        value: str, kind: str | None = None) -> None:
    """Mark files of one partition as old versions (is_current = 0).

    With `kind`, only files carrying that 'kind' tag are superseded, so
    re-fetching an indicator's data does not retire its definition file.
    """
    sql = ("UPDATE files SET is_current = 0 WHERE dataset=? AND zone=? "
           "AND partition_key=? AND partition_value=?")
    args = [dataset, zone, key, value]
    if kind:
        sql += " AND file_id IN (SELECT file_id FROM file_tags WHERE key='kind' AND value=?)"
        args.append(kind)
    con.execute(sql, args)


def add_lineage(con: sqlite3.Connection, curated_id: str, archive_ids: list[str],
                transform: str, transform_version: str) -> None:
    """Record which archive file(s) a curated file was built from."""
    con.execute("DELETE FROM lineage WHERE curated_file_id = ?", (curated_id,))
    con.executemany("INSERT INTO lineage VALUES (?,?,?,?)",
                    [(curated_id, a, transform, transform_version) for a in archive_ids])


def index_for_search(con: sqlite3.Connection, file_id: str, dataset: str, title: str,
                     body: str) -> None:
    """Add or replace a file's entry in the full-text search index."""
    if not has_fts(con):
        return
    con.execute("DELETE FROM catalog_search WHERE file_id = ?", (file_id,))
    con.execute("INSERT INTO catalog_search VALUES (?,?,?,?)", (file_id, dataset, title, body))


def find_files(con: sqlite3.Connection, dataset=None, domain=None, data_class=None,
               zone="curated", year=None, time_from=None, time_to=None, country=None,
               stat=None, current_only=True) -> list[sqlite3.Row]:
    """Metadata-guided file lookup: returns matching files without opening any of them.

    Every argument is optional; given ones are combined with AND.

    Args:
        dataset / domain / data_class / zone / year: exact matches on `files` columns.
        time_from, time_to: ISO strings; keeps files whose [time_min, time_max] overlaps.
        country: ISO code like 'JP'; keeps files that contain that country.
        stat: (column, low, high); keeps files whose value range for `column`
              overlaps [low, high], e.g. ('mag', 7, 10) = "may contain M7+ events".
        current_only: ignore superseded versions (default True).

    Returns:
        sqlite3.Row objects from `files`, ordered by path.
    """
    sql = ["SELECT f.* FROM files f WHERE 1=1"]
    args: list = []
    for col, val in (("dataset", dataset), ("domain", domain), ("data_class", data_class),
                     ("zone", zone), ("year", year)):
        if val is not None:
            sql.append(f"AND f.{col} = ?")
            args.append(val)
    if current_only:
        sql.append("AND f.is_current = 1")
    if time_from:
        sql.append("AND f.time_max >= ?")
        args.append(time_from)
    if time_to:
        sql.append("AND f.time_min <= ?")
        args.append(time_to)
    if country:
        sql.append("AND f.file_id IN (SELECT file_id FROM file_places WHERE country_code = ?)")
        args.append(country.upper())
    if stat:
        column, low, high = stat
        sql.append("AND f.file_id IN (SELECT file_id FROM file_stats WHERE column_name = ? "
                   "AND max_num >= ? AND min_num <= ?)")
        args += [column, low, high]
    sql.append("ORDER BY f.path")
    return con.execute(" ".join(sql), args).fetchall()


def search(con: sqlite3.Connection, text: str, limit: int = 20) -> list[sqlite3.Row]:
    """Full-text search over titles, places and descriptions (best matches first)."""
    if not has_fts(con):
        return []
    return con.execute(
        "SELECT s.file_id, s.dataset, s.title, f.path FROM catalog_search s "
        "JOIN files f ON f.file_id = s.file_id WHERE catalog_search MATCH ? "
        "ORDER BY rank LIMIT ?", (text, limit)).fetchall()


def summary(con: sqlite3.Connection) -> None:
    """Print what the lake holds, per dataset and zone, answered from metadata only."""
    rows = con.execute("""
        SELECT dataset, zone, COUNT(*) AS files, SUM(row_count) AS rows,
               SUM(raw_bytes) AS raw, SUM(stored_bytes) AS stored,
               MIN(time_min) AS t0, MAX(time_max) AS t1
        FROM files WHERE is_current = 1 GROUP BY dataset, zone ORDER BY dataset, zone""").fetchall()
    if not rows:
        print("catalog is empty - run an ingest first")
        return
    print(f"{'dataset':<14}{'zone':<9}{'files':>6}{'rows':>10}{'raw MB':>9}{'stored MB':>11}"
          f"{'ratio':>7}  time range")
    for r in rows:
        # Some curated files are built from many raw files (e.g. one World Bank year
        # file draws on every indicator), so their raw size is not recorded: show '-'.
        raw = f"{r['raw'] / 1e6:>9.2f}" if r["raw"] else f"{'-':>9}"
        ratio = f"{r['raw'] / r['stored']:>6.1f}x" if r["raw"] and r["stored"] else f"{'-':>7}"
        print(f"{r['dataset']:<14}{r['zone']:<9}{r['files']:>6}{(r['rows'] or 0):>10,}"
              f"{raw}{(r['stored'] or 0) / 1e6:>11.2f}{ratio}"
              f"  {(r['t0'] or '')[:10]} -> {(r['t1'] or '')[:10]}")
    print(f"\ncatalog file: {C.CATALOG_DB.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    """Command-line entry: summary | find | search."""
    ap = argparse.ArgumentParser(description="Inspect the MiniLake catalog")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("summary", help="what the lake holds")
    f = sub.add_parser("find", help="metadata-guided file lookup")
    f.add_argument("--dataset")
    f.add_argument("--domain")
    f.add_argument("--zone", default="curated")
    f.add_argument("--year", type=int)
    f.add_argument("--from", dest="time_from")
    f.add_argument("--to", dest="time_to")
    f.add_argument("--country")
    f.add_argument("--stat", nargs=3, metavar=("COLUMN", "LOW", "HIGH"))
    s = sub.add_parser("search", help="full-text search")
    s.add_argument("text")
    a = ap.parse_args()

    con = connect()
    if a.cmd == "summary":
        summary(con)
    elif a.cmd == "find":
        stat = (a.stat[0], float(a.stat[1]), float(a.stat[2])) if a.stat else None
        rows = find_files(con, dataset=a.dataset, domain=a.domain, zone=a.zone, year=a.year,
                          time_from=a.time_from, time_to=a.time_to, country=a.country, stat=stat)
        for r in rows:
            print(f"{r['path']}  ({r['row_count']:,} rows, {r['stored_bytes'] / 1e3:,.0f} KB)")
        print(f"{len(rows)} file(s)")
    elif a.cmd == "search":
        for r in search(con, a.text):
            print(f"[{r['dataset']}] {r['title']}  ->  {r['path']}")


if __name__ == "__main__":
    main()