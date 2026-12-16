"""Ask the lake questions in plain English; answer them through the catalog.

    uv run python src/queries.py ask "M7+ earthquakes in Japan since 2010"
    uv run python src/queries.py ask "wikipedia pages about Nepal mentioning landslide" --compare
    uv run python src/queries.py ask "M6+ earthquakes in low income countries 2015-2020"
    uv run python src/queries.py ask "population and hospital beds in South Asia 2015"
    uv run python src/queries.py parse "shallow major quakes near Chile before 2012"
    uv run python src/queries.py run all --compare      # the benchmark questions Q1..Q7
    uv run python src/queries.py inventory              # what is in the lake (catalog only)

1. PARSE - every filter that can be extracted from the question:
     years       '2011', '2010-2015', 'between 2008 and 2012', 'since 2015', 'before 2010'
     magnitude   'M7+', 'M6-7', 'magnitude 6.5 or more', 'above 7'; words: moderate (5-6),
                 strong (6-7), major (7-8), great (8+)
     depth       shallow (0-70 km), intermediate (70-300), deep (300+), 'depth under 20 km'
     countries   names, aliases, demonyms ('Japanese'), seismic regions ('Kuril Islands') -
                 matched without caring about capitals; cities via spaCy ('Kathmandu')
     groups      World Bank income groups ('low income') and regions ('South Asia') ->
                 turned into a country list using the World Bank country reference
     datasets    earthquake words -> earthquakes; page/article/mention -> wikipedia;
                 gdp/population/health... -> worldbank (+ which indicator columns)
     keywords    whatever is left ('tsunami', 'landslide') -> full-text search
     aggregate   'average magnitude', 'mean depth'

2. ANSWER (tier C, metadata-guided): the catalog picks the files that can match
   (year partitions, value ranges, country tags, full-text index); DuckDB reads only those.

3. COMPARE (--compare): the same question answered without the catalog -
     tier A: raw archive (decompress + parse CSV / JSON / HTML; NLP re-run on every page)
     tier B: curated Parquet, every file (Parquet's own min/max stats still help DuckDB)
   with files opened, MB in scope, time, and whether the answers agree.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics
import sys
import time
import unicodedata

import duckdb
import pandas as pd

import catalog
import config as C
import zones

MAG_WORDS = {"moderate": (5.0, 6.0), "strong": (6.0, 7.0), "major": (7.0, 8.0),
             "great": (8.0, 10.0)}
DEPTH_WORDS = {"shallow": (0, 70), "intermediate": (70, 300), "deep": (300, 800)}
DATASET_WORDS = {
    "earthquakes": {"earthquake", "earthquakes", "quake", "quakes", "seismic", "tremor",
                    "tremors", "epicentre", "epicenter", "usgs", "events", "event", "magnitude"},
    "wikipedia": {"wikipedia", "wiki", "page", "pages", "article", "articles", "text", "mention",
                  "mentions", "mentioning", "mentioned", "document", "documents", "about"},
}
# word(s) in the question -> World Bank column (only columns present in the data are used)
INDICATOR_WORDS = {
    "population density": "population_density_per_sq_km", "density": "population_density_per_sq_km",
    "population": "population_total", "urban": "urban_population_pct",
    "gdp": "gdp_per_capita_current_usd", "income per capita": "gdp_per_capita_current_usd",
    "ppp": "gdp_per_capita_ppp_constant_2021", "life expectancy": "life_expectancy_years",
    "health": "health_expenditure_pct_gdp", "hospital": "hospital_beds_per_1000",
    "beds": "hospital_beds_per_1000", "electricity": "electricity_access_pct",
    "internet": "internet_users_pct", "physicians": "physicians_per_1000",
    "poverty": "poverty_headcount_pct", "unemployment": "unemployment_pct",
}
INCOME_GROUPS = ["low income", "lower middle income", "upper middle income", "high income"]
STOPWORDS = set("""a an and are as at be between by did do does during each find for from give had
has have how i in into is it its list me more most near of on or over per show since than that the
their there these this those to under until up was were what when where which who why with within
years year all any many much number count average mean total files file data lake catalog about
or plus above below before after least greater less km depth m mw ml countries country regions
region world near around tell give get see we you""".split())

BENCHMARK = {
    "Q1": "M6+ earthquakes in Japan in 2023",
    "Q2": "major earthquakes in Indonesia",
    "Q3": "wikipedia pages mentioning tsunami",
    "Q4": "wikipedia pages about Nepal",
    "Q5": "M7+ earthquakes in low income countries",
    "Q6": "INVENTORY",
    "Q7": "average magnitude of all earthquakes",
}


def fold(text: str) -> str:
    """Lowercase and strip accents: 'Kahramanmaraş' -> 'kahramanmaras' (same as SQLite FTS)."""
    text = unicodedata.normalize("NFKD", str(text))
    return "".join(ch for ch in text if not unicodedata.combining(ch)).lower()


def lake(relative: str) -> str:
    """Catalog path -> path DuckDB can open (forward slashes on every OS)."""
    return str(zones.lake_path(relative)).replace("\\", "/")


# ---------------------------------------------------------------------------
# 1. Parse
# ---------------------------------------------------------------------------
class Parser:
    """Turns a question into filters. Built once; holds the place vocabulary."""

    def __init__(self, use_spacy: bool = True):
        """Load country/region vocabulary (fast) and, optionally, spaCy for city names."""
        from usgs import Gazetteer
        self.gaz = Gazetteer()
        self.places: dict[str, str] = dict(self.gaz.name_to_iso)
        from wiki import PlaceNLP
        self.places.update(PlaceNLP.DEMONYMS)
        self.places.update(PlaceNLP.EXTRA)
        self.places.update(self.gaz.REGIONS)
        self.places.pop("us", None)          # 'us' is an English word in questions
        self._place_re = re.compile(r"\b(" + "|".join(
            re.escape(p) for p in sorted(self.places, key=len, reverse=True)) + r")\b")
        self.nlp = None
        if use_spacy:
            try:
                self.nlp = PlaceNLP()
            except Exception:   # noqa: BLE001 - spaCy is a bonus for cities, not required
                self.nlp = None

    def parse(self, question: str) -> dict:
        """Extract every filter we understand; whatever is left becomes search keywords."""
        q = fold(question)
        used: list[tuple[int, int]] = []

        def take(m):
            used.append(m.span())
            return m

        f = {"question": question, "years": None, "mag": None, "depth": None, "countries": [],
             "country_names": [], "income_groups": [], "regions": [], "datasets": set(),
             "indicators": [], "keywords": [], "aggregate": None, "inventory": False}
        if re.search(r"\b(inventory|what is in the lake|what's in the lake)\b", q) or \
                question.strip().upper() == "INVENTORY":
            f["inventory"] = True
            return f

        # years
        m = (re.search(r"\bbetween (\d{4}) and (\d{4})\b", q)
             or re.search(r"\b(\d{4})\s*(?:-|–|to)\s*(\d{4})\b", q))
        if m:
            take(m)
            f["years"] = (int(m.group(1)), int(m.group(2)))
        elif m := re.search(r"\b(?:since|after|from) (\d{4})\b", q):
            take(m)
            f["years"] = (int(m.group(1)) + (q[m.start():m.start() + 5] == "after"), 9999)
        elif m := re.search(r"\b(?:before|until|up to) (\d{4})\b", q):
            take(m)
            f["years"] = (0, int(m.group(1)) - (q[m.start():m.start() + 6] == "before"))
        elif m := re.search(r"\b(19\d{2}|20\d{2})\b", q):
            take(m)
            f["years"] = (int(m.group(1)), int(m.group(1)))

        # magnitude
        if m := re.search(r"\bm\s?(\d(?:\.\d)?)\s*(?:-|–|to)\s*m?\s?(\d(?:\.\d)?)\b", q):
            take(m)
            f["mag"] = (float(m.group(1)), float(m.group(2)))
        elif m := re.search(r"\bm\s?(\d(?:\.\d)?)\s*\+", q):
            take(m)
            f["mag"] = (float(m.group(1)), 10.0)
        elif m := re.search(r"\bmagnitude\s*(?:of\s*)?(?:at least|above|over|greater than|>=?)?\s*"
                            r"(\d(?:\.\d)?)\s*(\+|or more|or above|and above)?", q):
            take(m)
            exact = not (m.group(2) or re.search(r"at least|above|over|greater|>", m.group(0)))
            v = float(m.group(1))
            f["mag"] = (v, v + 0.0999) if exact and "." in m.group(1) else (v, 10.0)
        elif m := re.search(r"\b(?:above|over|at least)\s*m?\s?(\d(?:\.\d)?)\b", q):
            take(m)
            f["mag"] = (float(m.group(1)), 10.0)
        else:
            for word, rng in MAG_WORDS.items():
                if m := re.search(rf"\b{word}\b", q):
                    take(m)
                    f["mag"] = rng
                    break

        # depth
        if m := re.search(r"\bdepth\s*(?:under|below|less than|<)\s*(\d+)", q):
            take(m)
            f["depth"] = (0, float(m.group(1)))
        elif m := re.search(r"\bdepth\s*(?:over|above|more than|>)\s*(\d+)", q):
            take(m)
            f["depth"] = (float(m.group(1)), 800)
        else:
            for word, rng in DEPTH_WORDS.items():
                if m := re.search(rf"\b{word}\b", q):
                    take(m)
                    f["depth"] = rng
                    break

        # World Bank groups (before countries: 'low income' must not be read otherwise)
        for g in sorted(INCOME_GROUPS, key=len, reverse=True):
            if m := re.search(rf"\b{g}\b", q):
                if not any(a <= m.start() < b for a, b in used):
                    take(m)
                    f["income_groups"].append(g)
        for region in ("south asia", "east asia & pacific", "east asia and pacific",
                       "europe & central asia", "europe and central asia",
                       "latin america & caribbean", "latin america and caribbean",
                       "sub-saharan africa", "north america", "middle east"):
            if m := re.search(rf"\b{re.escape(region)}\b", q):
                take(m)
                f["regions"].append(region.replace(" and ", " & "))

        # countries / regions / demonyms (case-insensitive, whole words)
        for m in self._place_re.finditer(q):
            if any(a <= m.start() < b for a, b in used):
                continue
            if re.match(r"\s+(ocean|ridge|plate)\b", q[m.end():]):    # 'Indian Ocean' is no country
                continue
            take(m)
            iso = self.places[m.group(1)]
            if iso not in f["countries"]:
                f["countries"].append(iso)
                f["country_names"].append(m.group(1))
        # cities via spaCy (needs the original capitals: 'Kathmandu')
        if self.nlp is not None:
            with self.nlp.nlp.select_pipes(enable=self.nlp.keep):
                for ent in self.nlp.nlp(question).ents:
                    if ent.label_ in ("GPE", "LOC"):
                        iso, method = self.nlp.resolve(ent.text, ent.label_)
                        if iso and iso not in f["countries"]:
                            f["countries"].append(iso)
                            f["country_names"].append(f"{ent.text} ({method})")
                            s = fold(question).find(fold(ent.text))
                            if s >= 0:
                                used.append((s, s + len(ent.text)))

        # aggregate
        if m := re.search(r"\b(average|mean|avg)\s+(magnitude|depth)\b", q):
            take(m)
            f["aggregate"] = ("avg", "mag" if m.group(2) == "magnitude" else "depth")

        # indicators -> worldbank
        for words, col in sorted(INDICATOR_WORDS.items(), key=lambda kv: -len(kv[0])):
            if m := re.search(rf"\b{re.escape(words)}\b", q):
                if not any(a <= m.start() < b for a, b in used):
                    take(m)
                    if col not in f["indicators"]:
                        f["indicators"].append(col)
        if f["indicators"] or re.search(r"\bworld bank\b", q):
            f["datasets"].add("worldbank")

        # datasets
        words = re.findall(r"[a-z][a-z\-]+", q)
        for ds, vocab in DATASET_WORDS.items():
            if vocab & set(words):
                f["datasets"].add(ds)
        if f["mag"] or f["depth"] or f["aggregate"]:
            f["datasets"].add("earthquakes")

        # keywords = what is left
        rest = list(q)
        for a, b in used:
            rest[a:b] = " " * (b - a)
        vocab = set().union(*DATASET_WORDS.values()) | set(MAG_WORDS) | set(DEPTH_WORDS)
        f["keywords"] = [w for w in re.findall(r"[a-z][a-z\-]{2,}", "".join(rest))
                         if w not in STOPWORDS and w not in vocab]
        # Leftover words search Wikipedia text only if Wikipedia was asked for or nothing
        # else matched; "urban share" in an indicator question must not pull in Wikipedia.
        if f["keywords"] and not f["datasets"]:
            f["datasets"].add("wikipedia")
        if not f["datasets"]:
            f["datasets"] = {"earthquakes", "wikipedia"} | ({"worldbank"} if f["countries"] else set())
        return f


def describe(f: dict) -> str:
    """One readable line per extracted filter."""
    parts = []
    if f["years"]:
        a, b = f["years"]
        parts.append(f"years {a}" if a == b else f"years {a if a else '...'}-{b if b < 9999 else '...'}")
    if f["mag"]:
        parts.append(f"magnitude {f['mag'][0]:g}-{f['mag'][1]:g}")
    if f["depth"]:
        parts.append(f"depth {f['depth'][0]:g}-{f['depth'][1]:g} km")
    if f["countries"]:
        parts.append("countries " + ", ".join(f"{c}<-{n}" for c, n in zip(f["countries"], f["country_names"])))
    if f["income_groups"]:
        parts.append("income " + ", ".join(f["income_groups"]))
    if f["regions"]:
        parts.append("regions " + ", ".join(f["regions"]))
    if f["indicators"]:
        parts.append("indicators " + ", ".join(f["indicators"]))
    if f["keywords"]:
        note = "" if "wikipedia" in f["datasets"] else " (unused: only Wikipedia text is keyword-searched)"
        parts.append("keywords " + ", ".join(f["keywords"]) + note)
    if f["aggregate"]:
        parts.append(f"aggregate {f['aggregate'][0]}({f['aggregate'][1]})")
    parts.append("datasets " + ", ".join(sorted(f["datasets"])))
    return " | ".join(parts)


# ---------------------------------------------------------------------------
# 2. Answer through the catalog (tier C) and without it (tiers A, B)
# ---------------------------------------------------------------------------
class Lake:
    """Query engine: one catalog connection, one DuckDB connection, timings per step."""

    def __init__(self):
        """Open the catalog and an in-memory DuckDB."""
        self.con = catalog.connect()
        self.db = duckdb.connect()

    # -- metadata helpers ---------------------------------------------------
    def files(self, dataset: str, zone: str = "curated", kind: str | None = None,
              years=None, countries=None, stats: dict | None = None) -> list:
        """Catalog lookup: current files of a dataset that CAN match the filters.

        years -> year partition; countries -> file_places; stats -> file value
        ranges overlap the requested ranges, e.g. {'mag': (7, 10)}.
        """
        sql = ["SELECT f.* FROM files f WHERE f.dataset=? AND f.zone=? AND f.is_current=1"]
        args: list = [dataset, zone]
        if kind:
            sql.append("AND f.file_id IN (SELECT file_id FROM file_tags WHERE key='kind' AND value=?)")
            args.append(kind)
        if years:
            sql.append("AND f.year BETWEEN ? AND ?")
            args += list(years)
        else:
            sql.append("AND f.year IS NOT NULL")
        if countries:
            sql.append(f"AND f.file_id IN (SELECT file_id FROM file_places WHERE country_code IN "
                       f"({','.join('?' * len(countries))}))")
            args += list(countries)
        for col, (lo, hi) in (stats or {}).items():
            sql.append("AND f.file_id IN (SELECT file_id FROM file_stats WHERE column_name=? "
                       "AND max_num >= ? AND min_num <= ?)")
            args += [col, lo, hi]
        return self.con.execute(" ".join(sql) + " ORDER BY f.year", args).fetchall()

    def group_countries(self, f: dict) -> tuple[list[str], str | None]:
        """Income groups / regions -> ISO2 country list, via the World Bank country reference."""
        if not (f["income_groups"] or f["regions"]):
            return f["countries"], None
        ref = self.con.execute("SELECT path FROM files WHERE dataset='worldbank' AND zone='curated' "
                               "AND partition_value='countries' AND is_current=1").fetchone()
        if not ref:
            return f["countries"], "World Bank country reference not ingested yet"
        where = []
        if f["income_groups"]:
            where.append("lower(income_group) IN (" + ",".join(f"'{g}'" for g in f["income_groups"]) + ")")
        if f["regions"]:
            where.append("(" + " OR ".join(f"lower(region) LIKE '{r.split(' &')[0]}%'"
                                           for r in f["regions"]) + ")")
        rows = self.db.execute(f"SELECT country_code FROM read_parquet('{lake(ref['path'])}') "
                               f"WHERE NOT is_aggregate AND country_code IS NOT NULL AND "
                               + " AND ".join(where)).fetchall()
        codes = sorted({r[0] for r in rows} | set(f["countries"]))
        return codes, None

    # -- earthquakes ----------------------------------------------------------
    def _eq_where(self, f: dict, countries, raw: bool = False) -> str:
        """SQL filter for earthquakes; raw=True uses only columns the raw CSV has."""
        w = ["1=1"]
        if f["years"]:
            a, b = f["years"]
            if raw:
                w.append(f"time >= '{max(a, 1900)}-01-01' AND time < '{min(b, 2999) + 1}-01-01'")
            else:
                w.append(f"year BETWEEN {a} AND {b}")
        if f["mag"]:
            w.append(f"mag >= {f['mag'][0]} AND mag < {f['mag'][1] + 1e-9}")
        if f["depth"]:
            w.append(f"depth >= {f['depth'][0]} AND depth < {f['depth'][1]}")
        if countries and not raw:
            w.append("country_code IN (" + ",".join(f"'{c}'" for c in countries) + ")")
        return " AND ".join(w)

    def earthquakes(self, f: dict, tier: str = "C", limit: int = 10) -> dict:
        """Answer the earthquake part of a question at tier A, B or C."""
        countries, note = self.group_countries(f)
        if (f["income_groups"] or f["regions"]) and not countries:
            return {"skip": note or "no country matches the group filter"}
        t0 = time.perf_counter()
        stats = {"mag": f["mag"]} if f["mag"] else {}
        if f["depth"]:
            stats["depth"] = f["depth"]
        if tier == "C":
            files = self.files("earthquakes", years=f["years"], countries=countries, stats=stats)
        elif tier == "B":
            files = self.files("earthquakes")
        else:
            if countries:
                return {"skip": "raw CSV has no country column - country is enrichment metadata"}
            files = self.files("earthquakes", zone="archive")
        t_meta = time.perf_counter() - t0
        paths = [lake(r["path"]) for r in files]
        if not paths:
            return {"count": 0, "files": 0, "mb": 0.0, "ms_meta": t_meta * 1000, "ms": t_meta * 1000,
                    "answer": 0, "rows": pd.DataFrame()}
        src = (f"read_csv({paths!r}, union_by_name=true)" if tier == "A"
               else f"read_parquet({paths!r}, union_by_name=true)")
        where = self._eq_where(f, countries, raw=(tier == "A"))
        t1 = time.perf_counter()
        if f["aggregate"]:
            col = f["aggregate"][1]
            n, val = self.db.execute(f"SELECT count(*), avg({col}) FROM {src} WHERE {where}").fetchone()
            rows = pd.DataFrame([{"events": n, f"avg_{col}": round(val, 4) if val is not None else None}])
            answer = (n, round(val, 4) if val is not None else None)
        else:
            cols = "time, mag, depth, place" + ("" if tier == "A" else ", country_code")
            rows = self.db.execute(f"SELECT {cols} FROM {src} WHERE {where} "
                                   f"ORDER BY mag DESC, time LIMIT {limit}").df()
            n = self.db.execute(f"SELECT count(*) FROM {src} WHERE {where}").fetchone()[0]
            answer = n
        t_data = time.perf_counter() - t1
        return {"count": n, "files": len(paths), "mb": sum(r["stored_bytes"] or 0 for r in files) / 1e6,
                "ms_meta": t_meta * 1000, "ms": (t_meta + t_data) * 1000, "answer": answer,
                "rows": rows, "countries_used": countries}

    # -- wikipedia ------------------------------------------------------------
    def wikipedia(self, f: dict, tier: str = "C", nlp=None, limit: int = 10) -> dict:
        """Pages matching year / country / keyword filters, at tier A, B or C."""
        countries, note = self.group_countries(f)
        if (f["income_groups"] or f["regions"]) and not countries:
            return {"skip": note or "no country matches the group filter"}
        t0 = time.perf_counter()
        if tier == "C":
            files = self.files("wikipedia", kind="text", years=f["years"], countries=countries)
            ids = [r["file_id"] for r in files]
            snippets = {}
            if f["keywords"] and ids and catalog.has_fts(self.con):
                match = " ".join('"' + k.replace('"', "") + '"' for k in f["keywords"])
                hits = self.con.execute(
                    "SELECT file_id, snippet(catalog_search, 3, '[', ']', ' ... ', 14) FROM "
                    "catalog_search WHERE catalog_search MATCH ? AND dataset='wikipedia' AND "
                    f"file_id IN ({','.join('?' * len(ids))})", [match, *ids]).fetchall()
                snippets = dict(hits)
                files = [r for r in files if r["file_id"] in snippets]
            years = sorted(r["year"] for r in files)
            rows = []
            for r in files[:limit]:
                places = self.con.execute(
                    "SELECT country_code, SUM(event_count) n FROM file_places WHERE file_id=? "
                    "GROUP BY 1 ORDER BY n DESC LIMIT 5", (r["file_id"],)).fetchall()
                kw = self.con.execute(
                    "SELECT term FROM doc_keywords k JOIN documents d USING(doc_id) "
                    "WHERE d.file_id=? ORDER BY rank LIMIT 6", (r["file_id"],)).fetchall()
                rows.append({"year": r["year"], "top_places": " ".join(p[0] for p in places),
                             "keywords": ", ".join(k[0] for k in kw),
                             "snippet": (snippets.get(r["file_id"]) or "")[:160]})
            ms = (time.perf_counter() - t0) * 1000
            return {"count": len(years), "files": 0, "mb": 0.0, "ms_meta": ms, "ms": ms,
                    "answer": years, "rows": pd.DataFrame(rows), "countries_used": countries}

        # Tiers A / B: no catalog shortcuts - read every page and recompute what is needed.
        from wiki import plain, strip_noise, to_markdown
        from bs4 import BeautifulSoup
        zone = "archive" if tier == "A" else "curated"
        files = self.files("wikipedia", zone=zone, kind="page" if tier == "A" else "text")
        years, mb = [], 0.0
        for r in files:
            # A manual scan has no year index to consult: it opens every page, then filters.
            mb += (r["stored_bytes"] or 0) / 1e6
            if tier == "A":
                html = zones.read_archived(zones.lake_path(r["path"]))
                text = plain("\n".join(s["text_md"] for s in to_markdown(
                    strip_noise(BeautifulSoup(html, "lxml")))[0]))
            else:
                text = plain("\n".join(pd.read_parquet(zones.lake_path(r["path"]),
                                                       columns=["text_md"])["text_md"]))
            if f["years"] and not f["years"][0] <= r["year"] <= f["years"][1]:
                continue
            body = fold(text)
            if f["keywords"] and not all(re.search(rf"\b{re.escape(k)}\b", body)
                                         for k in f["keywords"]):
                continue
            if countries:
                nlp = nlp or __import__("wiki").PlaceNLP()
                found = {p[0] for p in nlp.analyse(text)[0]}
                if not found & set(countries):
                    continue
            years.append(r["year"])
        ms = (time.perf_counter() - t0) * 1000
        return {"count": len(years), "files": len(files), "mb": mb, "ms_meta": 0.0, "ms": ms,
                "answer": sorted(years), "rows": pd.DataFrame({"year": sorted(years)}),
                "countries_used": countries}

    # -- worldbank ------------------------------------------------------------
    def worldbank(self, f: dict, tier: str = "C", limit: int = 15) -> dict:
        """Indicator values for the matching countries and years (country rows only)."""
        countries, note = self.group_countries(f)
        if (f["income_groups"] or f["regions"]) and not countries and note:
            return {"skip": note}
        t0 = time.perf_counter()
        files = (self.files("worldbank", kind="indicators", years=f["years"], countries=countries)
                 if tier == "C" else self.files("worldbank", kind="indicators"))
        t_meta = time.perf_counter() - t0
        if not files:
            return {"skip": "no World Bank year files in the lake yet"}
        paths = [lake(r["path"]) for r in files]
        have = {r[0] for r in self.con.execute(
            f"SELECT DISTINCT column_name FROM file_columns WHERE file_id IN "
            f"({','.join('?' * len(files))})", [r["file_id"] for r in files])}
        cols = [c for c in (f["indicators"] or [c for c, *_ in C.WB_INDICATORS.values()]) if c in have]
        if not cols:
            return {"skip": "requested indicators are not in the World Bank files"}
        w = ["NOT is_aggregate"]
        if f["years"]:
            w.append(f"year BETWEEN {f['years'][0]} AND {f['years'][1]}")
        if countries:
            w.append("country_code IN (" + ",".join(f"'{c}'" for c in countries) + ")")
        t1 = time.perf_counter()
        src = f"read_parquet({paths!r}, union_by_name=true)"
        where = " AND ".join(w)
        nonnull = " + ".join(f"count({c})" for c in cols)
        n = self.db.execute(f"SELECT {nonnull} FROM {src} WHERE {where}").fetchone()[0]
        rows = self.db.execute(f"SELECT country_name, year, {', '.join(cols)} FROM {src} "
                               f"WHERE {where} ORDER BY year, country_name LIMIT {limit}").df()
        ms = (time.perf_counter() - t0) * 1000
        return {"count": n, "files": len(paths), "mb": sum(r["stored_bytes"] or 0 for r in files) / 1e6,
                "ms_meta": t_meta * 1000, "ms": ms, "data_ms": (time.perf_counter() - t1) * 1000,
                "answer": n, "rows": rows, "countries_used": countries}

    def worldbank_raw(self, f: dict) -> dict:
        """Tier A for the World Bank: parse every raw JSON page and count matching values."""
        countries, note = self.group_countries(f)
        t0 = time.perf_counter()
        files = self.files("worldbank", zone="archive", kind="data")
        if not files:
            return {"skip": "no World Bank raw pages in the lake yet"}
        codes = {code for code, v in C.WB_INDICATORS.items()
                 if not f["indicators"] or v[0] in f["indicators"]}
        ref = self.con.execute("SELECT path FROM files WHERE dataset='worldbank' AND zone='archive' "
                               "AND partition_value='countries' AND is_current=1").fetchall()
        aggregates = set()
        for r in ref:
            for c in json.loads(zones.read_archived(zones.lake_path(r["path"])))[1]:
                if (c.get("region") or {}).get("value") == "Aggregates":
                    aggregates.add(c["iso2Code"])
        n, mb = 0, 0.0
        for r in files:
            mb += (r["stored_bytes"] or 0) / 1e6
            for rec in json.loads(gzip.decompress(open(zones.lake_path(r["path"]), "rb").read()))[1] or []:
                cid = (rec.get("country") or {}).get("id")
                year = int(rec["date"])
                if rec.get("value") is None or cid in aggregates:
                    continue
                if (rec.get("indicator") or {}).get("id") not in codes:
                    continue
                if f["years"] and not f["years"][0] <= year <= f["years"][1]:
                    continue
                if countries and cid not in countries:
                    continue
                n += 1
        ms = (time.perf_counter() - t0) * 1000
        return {"count": n, "files": len(files), "mb": mb, "ms_meta": 0.0, "ms": ms, "answer": n,
                "rows": pd.DataFrame()}

    # -- inventory ------------------------------------------------------------
    def inventory(self) -> pd.DataFrame:
        """What the lake holds, from the catalog only (0 data files opened)."""
        return pd.read_sql_query("""
            SELECT f.dataset, d.data_class, f.zone, COUNT(*) AS files, SUM(f.row_count) AS rows,
                   ROUND(SUM(f.raw_bytes) / 1e6, 2) AS raw_mb, ROUND(SUM(f.stored_bytes) / 1e6, 2) AS stored_mb,
                   MIN(f.year) AS first_year, MAX(f.year) AS last_year,
                   GROUP_CONCAT(DISTINCT f.stored_format) AS formats
            FROM files f LEFT JOIN datasets d USING (dataset)
            WHERE f.is_current = 1 GROUP BY f.dataset, f.zone ORDER BY f.dataset, f.zone""", self.con)


# ---------------------------------------------------------------------------
# 3. Commands
# ---------------------------------------------------------------------------
def _timed(fn, repeat: int):
    """Run fn `repeat` times; return (last result, median ms)."""
    out, times = None, []
    for _ in range(repeat):
        t = time.perf_counter()
        out = fn()
        times.append((time.perf_counter() - t) * 1000)
    if isinstance(out, dict) and "ms" in out:
        out = {**out, "ms": statistics.median(times)}
    return out


def answer(lake_: Lake, parser: Parser, question: str, compare: bool = False, repeat: int = 3,
           limit: int = 10, quiet: bool = False) -> list[dict]:
    """Parse a question, answer it per dataset (tier C), optionally compare with tiers A and B.

    Returns one dict per (dataset, tier) for benchmarking.
    """
    f = parser.parse(question)
    out = []
    if not quiet:
        print(f"\nQ: {question}")
    if f["inventory"]:
        t = time.perf_counter()
        inv = lake_.inventory()
        ms = (time.perf_counter() - t) * 1000
        if not quiet:
            print("parsed: inventory (catalog only)\n")
            print(inv.to_string(index=False))
            print(f"\n[C catalog] 0 data files opened | {ms:.1f} ms")
        return [{"question": question, "dataset": "catalog", "tier": "C", "files": 0, "mb": 0.0,
                 "ms": ms, "count": len(inv), "agree": True}]
    if not quiet:
        print(f"parsed: {describe(f)}")
    nlp = parser.nlp
    for ds in ("earthquakes", "wikipedia", "worldbank"):
        if ds not in f["datasets"]:
            continue
        tiers = ["C", "B", "A"] if compare else ["C"]
        results = {}
        for tier in tiers:
            if ds == "earthquakes":
                fn = lambda t=tier: lake_.earthquakes(f, t, limit)            # noqa: E731
            elif ds == "wikipedia":
                fn = lambda t=tier: lake_.wikipedia(f, t, nlp, limit)        # noqa: E731
            else:
                fn = (lambda t=tier: lake_.worldbank(f, t, limit)) if tier != "A" \
                    else (lambda: lake_.worldbank_raw(f))                    # noqa: E731
            # Manual Wikipedia tiers re-parse every page (and may run spaCy): time them once.
            results[tier] = _timed(fn, 1 if ds == "wikipedia" and tier != "C" else repeat)
        c = results["C"]
        if not quiet:
            print(f"\n== {ds} ==")
        if "skip" in c:
            if not quiet:
                print(f"  skipped: {c['skip']}")
            continue
        if not quiet:
            label = "events" if ds == "earthquakes" else "pages" if ds == "wikipedia" else "values"
            print(f"  {c['count']:,} {label}")
            if len(c["rows"]):
                with pd.option_context("display.max_colwidth", 70, "display.width", 200):
                    print("  " + c["rows"].to_string(index=False).replace("\n", "\n  "))
        answers = {t: r.get("answer") for t, r in results.items() if "skip" not in r}
        agree = len({json.dumps(a, default=str) for a in answers.values()}) <= 1
        for tier in tiers:
            r = results[tier]
            name = {"A": "A raw archive ", "B": "B curated scan", "C": "C catalog     "}[tier]
            if "skip" in r:
                if not quiet:
                    print(f"  [{name}] n/a - {r['skip']}")
                continue
            if not quiet:
                meta = f" (catalog lookup {r['ms_meta']:.1f} ms)" if tier == "C" else ""
                print(f"  [{name}] {r['files']:>3} files | {r['mb']:6.2f} MB in scope | "
                      f"{r['ms']:9.1f} ms{meta}")
            out.append({"question": question, "dataset": ds, "tier": tier, "files": r["files"],
                        "mb": round(r["mb"], 4), "ms": round(r["ms"], 2), "count": r["count"],
                        "agree": agree})
        if compare and not quiet:
            print(f"  answers agree across tiers: {agree}")
            if not agree:
                for t, a in answers.items():
                    shown = a if not isinstance(a, list) or len(a) < 12 else f"{len(a)} items"
                    print(f"    tier {t}: {shown}")
                print("    (tier A reads raw files, including rows that curation moved to _rejects;"
                      " see lake/curated/_rejects)")
    return out


def main() -> int:
    """Command-line entry point: ask | parse | run | inventory."""
    ap = argparse.ArgumentParser(description="Ask MiniLake questions in plain English")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="answer a question through the catalog")
    a.add_argument("question")
    a.add_argument("--compare", action="store_true", help="also answer without the catalog (tiers A, B)")
    a.add_argument("--limit", type=int, default=10)
    p = sub.add_parser("parse", help="only show the filters extracted from a question")
    p.add_argument("question")
    r = sub.add_parser("run", help="benchmark questions: Q1..Q7 or all")
    r.add_argument("which", nargs="?", default="all")
    r.add_argument("--compare", action="store_true")
    r.add_argument("--repeat", type=int, default=3)
    sub.add_parser("inventory", help="what is in the lake (catalog only)")
    args = ap.parse_args()

    if args.cmd == "inventory":
        answer(Lake(), Parser(use_spacy=False), "INVENTORY")
        return 0
    parser = Parser()
    if args.cmd == "parse":
        print(describe(parser.parse(args.question)))
        return 0
    lake_ = Lake()
    if args.cmd == "ask":
        answer(lake_, parser, args.question, args.compare, limit=args.limit)
        return 0
    keys = list(BENCHMARK) if args.which == "all" else [args.which.upper()]
    for k in keys:
        print(f"\n{'=' * 80}\n{k}", end="")
        answer(lake_, parser, BENCHMARK[k], args.compare, args.repeat)
    return 0


if __name__ == "__main__":
    sys.exit(main())
