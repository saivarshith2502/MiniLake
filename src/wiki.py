"""Wikipedia yearly earthquake lists: the unstructured source of MiniLake.

One page per year, "List of earthquakes in YYYY" (2005-2024). A page is MIXED
content, so it is split into two kinds of output:

    tables  --pd.read_html--> standard schema  -> wiki_events   (structured)
    prose   --clean--> Markdown (headings, bullet lists kept; tables, references,
                       navigation boxes dropped)  -> wikipedia     (unstructured)

    Wikipedia API --fetch--> landing --gzip--> archive (.html.gz) --curate--> Parquet + .md
                                                     \\                          \\
                                                      +-------- metadata -------+--> catalog

Metadata the text alone would not give you, created here:
    * year            from the URL pattern (List_of_earthquakes_in_YYYY), method=url
    * page/revision   from the Parsoid HTML head (mw:pageId, revision in `about`)
    * structure       section count, bullet-list count, table count, headings
    * places          spaCy GPE/LOC/NORP entities -> ISO country codes (geonamescache)
    * organisations   spaCy ORG entities (USGS, EMSC, BMKG ...)
    * keywords        TF-IDF top terms per page, computed across all pages (pass 2)
    * strongest event magnitude + date of the year's strongest quake (from its table)

Wikimedia's API policy requires a User-Agent with real contact details, so this
module refuses to fetch while MINILAKE_CONTACT is still the placeholder.

Commands (run from the project root):
    uv run python src/wiki.py plan                   # robots evidence + contact check, no download
    uv run python src/wiki.py ingest --years 2023    # one year
    uv run python src/wiki.py ingest                 # all missing years
    uv run python src/wiki.py recurate               # rebuild curated + metadata from archive
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import time
from collections import Counter
from urllib.parse import quote
from urllib.robotparser import RobotFileParser

import dateparser
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from bs4 import BeautifulSoup, NavigableString, Tag
from tqdm import tqdm

import catalog
import config as C
import zones

DATASET = "wikipedia"
EVENTS = "wiki_events"
TRANSFORM_VERSION = "wiki-curate-1.0"
MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}
ROMAN = {"I": 1, "II": 2, "III": 3, "IV": 4, "V": 5, "VI": 6, "VII": 7, "VIII": 8, "IX": 9,
         "X": 10, "XI": 11, "XII": 12}
# Everything that is not readable prose. Removed before the Markdown conversion.
NOISE = ["table", "style", "script", "link", "meta", "figure", "sup.reference", "sup.mw-ref",
         ".mw-references-wrap", "ol.references", ".reflist", ".navbox", ".navbox-styles",
         ".vertical-navbox", ".sidebar", ".hatnote", ".infobox", ".metadata", ".noprint",
         ".ambox", ".mbox-small", ".portalbox", ".side-box", ".gallery", ".thumb",
         ".shortdescription", ".mw-empty-elt", "[role=navigation]"]


# The standard events schema is FIXED: every year's file has the same columns and
# types even when that year's tables lack a field (2008 has no injury column; it is
# stored as an all-null double, not as a "null"-typed column DuckDB cannot combine).
EVENTS_SCHEMA = pa.schema([
    ("year", pa.int64()), ("table_kind", pa.string()), ("source_table", pa.int64()),
    ("section", pa.string()), ("rank", pa.float64()), ("date", pa.timestamp("ns")),
    ("magnitude", pa.float64()), ("deaths_min", pa.float64()), ("deaths_max", pa.float64()),
    ("injuries", pa.float64()), ("depth_km", pa.float64()), ("mmi", pa.float64()),
    ("mmi_text", pa.string()), ("location", pa.string()), ("country_code", pa.string()),
    ("country_method", pa.string()), ("event", pa.string()), ("notes", pa.string()),
    ("month", pa.float64())])
TABLES_SCHEMA = pa.schema([
    ("table_index", pa.int64()), ("table_kind", pa.string()), ("section", pa.string()),
    ("row", pa.int64()), ("column", pa.string()), ("value", pa.string())])
TEXT_SCHEMA = pa.schema([
    ("doc_id", pa.string()), ("title", pa.string()), ("year", pa.int64()),
    ("section_index", pa.int64()), ("level", pa.int64()), ("heading", pa.string()),
    ("text_md", pa.string()), ("word_count", pa.int64())])


class PayloadError(Exception):
    """A downloaded page is unusable (not HTML, empty, wrong page...)."""


# ---------------------------------------------------------------------------
# HTTP: one Session, visible retries
# ---------------------------------------------------------------------------
class WikiClient:
    """Talks to Wikipedia's REST API through one requests.Session.

    Same pattern as WorldBankClient: our policy-compliant User-Agent on every call,
    a short pause between calls, and a visible retry loop (3 attempts, 2 s / 4 s
    waits). Only timeouts, connection errors, 429 and 5xx are retried; a 404
    (page does not exist) fails at once.
    """

    def __init__(self):
        """Create the session with our User-Agent."""
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": C.USER_AGENT})
        self._last_call = 0.0

    def __enter__(self) -> "WikiClient":
        """Return the client for a `with` block."""
        return self

    def __exit__(self, *exc) -> None:
        """Close the connections."""
        self.session.close()

    def _pause(self) -> None:
        """Keep at least WIKI_DELAY_S seconds between requests."""
        wait = C.WIKI_DELAY_S - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def raw(self, url: str) -> requests.Response:
        """Plain GET without status checks (robots.txt)."""
        self._pause()
        return self.session.get(url, timeout=C.WIKI_TIMEOUT)

    def page_html(self, title: str, label: str) -> tuple[bytes, str, dict]:
        """Fetch one page as Parsoid HTML. Returns (body, final URL, selected headers)."""
        url = C.WIKI_PAGE_URL.format(title=quote(title, safe=""))
        for attempt in range(1, C.WIKI_MAX_ATTEMPTS + 1):
            self._pause()
            try:
                resp = self.session.get(url, timeout=C.WIKI_TIMEOUT)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise requests.HTTPError(f"HTTP {resp.status_code}")
                resp.raise_for_status()                    # other 4xx: not retried
                headers = {k: resp.headers.get(k) for k in
                           ("Content-Type", "ETag", "Last-Modified", "Content-Language")}
                return resp.content, resp.url, headers
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                retryable = not (isinstance(exc, requests.HTTPError) and exc.response is not None
                                 and 400 <= exc.response.status_code < 500
                                 and exc.response.status_code != 429)
                if not retryable or attempt == C.WIKI_MAX_ATTEMPTS:
                    raise
                wait = 2 * attempt
                tqdm.write(f"  {label}: attempt {attempt}/{C.WIKI_MAX_ATTEMPTS} failed "
                           f"({type(exc).__name__}: {str(exc)[:80]}) - retrying in {wait} s")
                time.sleep(wait)
        raise RuntimeError("unreachable")


def contact_ok() -> bool:
    """False while MINILAKE_CONTACT is unset (Wikimedia rejects non-compliant User-Agents)."""
    return "example.com" not in C.CONTACT


def page_title(year: int) -> str:
    """URL title of a year's page: 'List_of_earthquakes_in_2023'."""
    return C.WIKI_TITLE.format(year=year)


# ---------------------------------------------------------------------------
# HTML -> page metadata, tables, Markdown
# ---------------------------------------------------------------------------
def check_html(body: bytes, content_type: str | None, year: int) -> BeautifulSoup:
    """File-level checks: HTML content type, a real body, the right page. Returns the soup."""
    if content_type and "html" not in content_type.lower():
        raise PayloadError(f"expected HTML, got Content-Type {content_type!r}")
    soup = BeautifulSoup(body, "lxml")
    if soup.body is None or len(soup.body.get_text(strip=True)) < 500:
        raise PayloadError("page body missing or almost empty")
    title = page_meta(soup, body)["title"] or ""
    if str(year) not in title:
        raise PayloadError(f"unexpected page title {title!r}")
    return soup


def page_meta(soup: BeautifulSoup, body: bytes) -> dict:
    """Title, page id and revision id from the Parsoid HTML head (None when absent)."""
    pid = soup.find("meta", attrs={"property": "mw:pageId"})
    rev = re.search(rb'Special:Redirect/revision/(\d+)', body[:5000])
    return {"title": soup.title.get_text(strip=True) if soup.title else None,
            "page_id": int(pid["content"]) if pid and pid.get("content", "").isdigit() else None,
            "revision_id": int(rev.group(1)) if rev else None}


def heading_before(el: Tag) -> str | None:
    """Text of the nearest heading above an element: the table's context ('January')."""
    h = el.find_previous(["h2", "h3", "h4"])
    return h.get_text(" ", strip=True) if h else None


def norm_header(text: str) -> str:
    """'Depth (km)[1]' -> 'depth km'; 'M w' -> 'm w'."""
    text = re.sub(r"\[[^\]]*\]", "", str(text))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def read_table(table: Tag) -> pd.DataFrame:
    """One wikitable -> DataFrame of strings, with two-level headers flattened.

    Footnote markers and flag icons are removed first; hidden sort keys are
    skipped by read_html (displayed_only=True). 'Casualties' over 'Dead' /
    'Injured' becomes 'Casualties Dead' / 'Casualties Injured'.
    """
    t = BeautifulSoup(str(table), "lxml")
    for junk in t.select("sup, .flagicon, style, .sortkey"):
        junk.decompose()
    df = pd.read_html(io.StringIO(str(t)), displayed_only=True)[0]
    if isinstance(df.columns, pd.MultiIndex):
        flat = []
        for col in df.columns:
            parts = [str(p) for p in col if not str(p).startswith("Unnamed")]
            parts = [p for i, p in enumerate(parts) if p not in parts[:i]]  # drop repeats
            flat.append(" ".join(parts) or f"col{len(flat)}")
        df.columns = flat
    df.columns = [str(c) for c in df.columns]
    df = df.astype("object").where(df.notna(), None)
    return df.map(lambda v: None if v is None else str(v).strip())


STANDARD = [  # (test on normalised header, standard column) - first match wins
    (lambda h: h == "rank", "rank"),
    (lambda h: "death toll" in h or "dead" in h or "deaths" in h or "fatal" in h, "deaths"),
    (lambda h: "injur" in h, "injuries"),
    (lambda h: h in ("mw", "m w", "mag", "magnitude", "m", "ms", "mb") or h.startswith("magnitude"),
     "magnitude"),
    (lambda h: "depth" in h, "depth_km"),
    (lambda h: "mmi" in h or "intensity" in h, "mmi"),
    (lambda h: h == "date" or h.startswith("date"), "date"),
    (lambda h: "location" in h or "country" in h or "region" in h, "location"),
    (lambda h: h == "event" or h.startswith("event"), "event"),
    (lambda h: "note" in h, "notes"),
]


def map_columns(columns) -> dict[str, str]:
    """Raw header -> standard name, for the headers we understand (others are left out)."""
    out = {}
    for c in columns:
        h = norm_header(c)
        for test, name in STANDARD:
            if test(h) and name not in out.values():
                out[c] = name
                break
    return out


def classify(df: pd.DataFrame, mapping: dict) -> str:
    """deadliest | strongest | monthly | counts | other, from the table's columns."""
    std = [mapping.get(c) for c in df.columns]
    if std and std[0] == "rank" and len(std) > 1:
        return {"deaths": "deadliest", "magnitude": "strongest"}.get(std[1], "other")
    if "date" in std and "location" in std and "rank" not in std:
        return "monthly"
    if df.columns.size > 3 and sum(norm_header(c).isdigit() for c in df.columns) >= 3:
        return "counts"
    return "other"


def _num(text, pick: str = "first"):
    """First (or min/max) number in a cell: '59,488–62,013' -> 59488 / 62013; '-' -> None."""
    if text is None:
        return None
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", str(text).replace(",", ""))]
    if not nums:
        return None
    return {"first": nums[0], "min": min(nums), "max": max(nums)}[pick]


def _mmi(text):
    """'XII (Extreme)' -> 12."""
    m = re.match(r"\s*(XII|XI|IX|X|VIII|VII|VI|IV|V|III|II|I)\b", str(text or ""))
    return ROMAN[m.group(1)] if m else None


def _location(text):
    """Remove flag-text duplication: 'China China, Sichuan' -> 'China, Sichuan'."""
    if not text:
        return None
    return re.sub(r"^(.+?)\s+\1(?=,|\s|$)", r"\1", str(text).strip())


def _date(text, year: int, month: int | None):
    """'February 6' -> 2023-02-06; '6' under a 'February' heading -> 2023-02-06."""
    if not text:
        return None
    t = str(text).strip()
    if re.fullmatch(r"\d{1,2}", t) and month:
        try:
            return pd.Timestamp(year=year, month=month, day=int(t))
        except ValueError:
            return None
    d = dateparser.parse(f"{t} {year}", settings={"PREFER_DAY_OF_MONTH": "first",
                                                  "REQUIRE_PARTS": ["month"]})
    return pd.Timestamp(d.date()) if d else None


def extract_tables(soup: BeautifulSoup) -> list[dict]:
    """Every data table (class 'wikitable') with its context, kind and column mapping."""
    out = []
    for i, table in enumerate(soup.select("table.wikitable")):
        try:
            df = read_table(table)
        except ValueError:                      # read_html found no usable table
            continue
        mapping = map_columns(df.columns)
        heading = heading_before(table)
        out.append({"index": i, "heading": heading, "kind": classify(df, mapping),
                    "month": MONTHS.get((heading or "").strip().lower()),
                    "df": df, "mapping": mapping})
    return out


def standardise(tables: list[dict], year: int, gaz) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deadliest / strongest / monthly tables -> one standard events table (+ rejected rows)."""
    rows, bad = [], []
    for t in tables:
        if t["kind"] not in ("deadliest", "strongest", "monthly"):
            continue
        df = t["df"].rename(columns=t["mapping"])
        for _, r in df.iterrows():
            get = lambda k: r.get(k) if k in df.columns else None  # noqa: E731
            loc = _location(get("location"))
            iso, method = gaz.from_place(loc) if loc else (None, None)
            row = {"year": year, "table_kind": t["kind"], "source_table": t["index"],
                   "section": t["heading"], "rank": _num(get("rank")),
                   "date": _date(get("date"), year, t["month"]),
                   "magnitude": _num(get("magnitude")),
                   "deaths_min": _num(get("deaths"), "min"), "deaths_max": _num(get("deaths"), "max"),
                   "injuries": _num(get("injuries"), "min"), "depth_km": _num(get("depth_km")),
                   "mmi": _mmi(get("mmi")), "mmi_text": get("mmi"), "location": loc,
                   "country_code": iso, "country_method": method or "unresolved",
                   "event": get("event"), "notes": get("notes")}
            # Repeated header rows and footnote rows carry neither magnitude nor deaths.
            if row["magnitude"] is None and row["deaths_min"] is None:
                bad.append({**row, "reason": "no magnitude and no deaths (header/footnote row)"})
            elif row["magnitude"] is not None and not 0 < row["magnitude"] < 10.5:
                bad.append({**row, "reason": "magnitude out of range"})
            else:
                rows.append(row)
    events = pd.DataFrame(rows)
    if len(events):
        events["date"] = pd.to_datetime(events["date"])
        events["month"] = events["date"].dt.month
        for col in ("rank", "magnitude", "deaths_min", "deaths_max", "injuries", "depth_km",
                    "mmi", "month"):
            events[col] = pd.to_numeric(events[col], errors="coerce").astype("float64")
    return events, pd.DataFrame(bad)


def tables_long(tables: list[dict]) -> pd.DataFrame:
    """Every table cell as one row (table, kind, section, row, column, value).

    Tables on these pages all have different columns; this long shape stores
    them in ONE file without forcing a common schema (the raw tables, as read).
    """
    parts = []
    for t in tables:
        df = t["df"].reset_index(names="row")
        long = df.melt(id_vars="row", var_name="column", value_name="value")
        long["value"] = long["value"].astype("object")
        long.insert(0, "section", t["heading"])
        long.insert(0, "table_kind", t["kind"])
        long.insert(0, "table_index", t["index"])
        parts.append(long)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def strip_noise(soup: BeautifulSoup) -> BeautifulSoup:
    """Remove tables, references, navigation, images and the reference-type sections."""
    body = BeautifulSoup(str(soup.body), "lxml").body
    for sel in NOISE:
        for el in body.select(sel):
            el.decompose()
    for h in body.find_all(["h2", "h3"]):
        if h.get_text(" ", strip=True).lower() in C.WIKI_DROP_SECTIONS:
            sec = h.find_parent("section")
            if sec is not None:
                sec.decompose()                        # Parsoid wraps each section
            else:
                level = int(h.name[1])
                for sib in list(h.find_next_siblings()):
                    if sib.name in ("h1", "h2", "h3")[:level]:
                        break
                    sib.decompose()
                h.decompose()
    return body


def _inline(node) -> str:
    """Inline text of an element with **bold** and *italic* kept, links as plain text."""
    out = []
    for ch in node.children:
        if isinstance(ch, NavigableString):
            out.append(str(ch))
        elif isinstance(ch, Tag):
            if ch.name in ("ul", "ol", "dl"):          # nested lists handled by the caller
                continue
            inner = _inline(ch)
            if ch.name in ("b", "strong") and inner.strip():
                out.append(f"**{inner.strip()}**")
            elif ch.name in ("i", "em") and inner.strip():
                out.append(f"*{inner.strip()}*")
            elif ch.name == "br":
                out.append(" ")
            else:
                out.append(inner)
    return re.sub(r"\s+", " ", "".join(out))


def to_markdown(body: Tag) -> tuple[list[dict], int]:
    """Cleaned body -> sections of Markdown text, plus the number of lists.

    Headings become '##', paragraphs stay paragraphs, <ul>/<ol> become '-' / '1.'
    items (nested lists indented two spaces per level), <dl> becomes '**term**'
    lines and <blockquote> becomes '>' lines.

    Returns:
        ([{"index", "level", "heading", "text_md"}...], list_count)
    """
    blocks: list[tuple] = []
    lists = 0

    def walk_list(lst: Tag, depth: int):
        for n, li in enumerate(lst.find_all("li", recursive=False), start=1):
            marker = f"{n}." if lst.name == "ol" else "-"
            text = _inline(li).strip()
            if text:
                blocks.append(("item", f"{'  ' * depth}{marker} {text}"))
            for sub in li.find_all(["ul", "ol"], recursive=False):
                walk_list(sub, depth + 1)

    def walk(node: Tag):
        nonlocal lists
        for ch in node.children:
            if isinstance(ch, NavigableString):
                text = str(ch).strip()
                if text:
                    blocks.append(("para", re.sub(r"\s+", " ", text)))
            elif not isinstance(ch, Tag):
                continue
            elif re.fullmatch(r"h[1-6]", ch.name):
                blocks.append(("heading", int(ch.name[1]), ch.get_text(" ", strip=True)))
            elif ch.name == "p":
                text = _inline(ch).strip()
                if text:
                    blocks.append(("para", text))
            elif ch.name in ("ul", "ol"):
                lists += 1
                walk_list(ch, 0)
                blocks.append(("break",))
            elif ch.name == "dl":
                for item in ch.find_all(["dt", "dd"], recursive=False):
                    text = _inline(item).strip()
                    if text:
                        blocks.append(("para", f"**{text}**" if item.name == "dt" else text))
            elif ch.name == "blockquote":
                blocks.append(("para", "> " + _inline(ch).strip()))
            else:
                walk(ch)                               # section, div, span ...

    walk(body)
    sections = [{"index": 0, "level": 1, "heading": "Introduction", "lines": []}]
    for b in blocks:
        if b[0] == "heading":
            sections.append({"index": len(sections), "level": b[1], "heading": b[2], "lines": []})
        elif b[0] == "item":
            sections[-1]["lines"].append(("item", b[1]))
        elif b[0] == "para":
            sections[-1]["lines"].append(("para", b[1]))
        else:
            sections[-1]["lines"].append(("break", ""))
    out = []
    for s in sections:
        md, prev = [f"{'#' * max(s['level'], 2)} {s['heading']}" if s["index"] else ""], None
        for kind, text in s["lines"]:
            if kind == "break":
                prev = None
                continue
            if not (kind == "item" and prev == "item"):
                md.append("")                          # blank line between blocks
            md.append(text)
            prev = kind
        text_md = "\n".join(md).strip()
        if s["lines"] or s["index"]:
            out.append({"index": s["index"], "level": s["level"], "heading": s["heading"],
                        "text_md": text_md})
    return [o for o in out if o["text_md"]], lists


def plain(md: str) -> str:
    """Markdown -> plain text for NLP and search (markers removed, words kept).

    Each line (heading, list item) is closed with a full stop if it has none, so
    spaCy does not glue two bullet points into one entity ("Rescue International").
    """
    text = re.sub(r"^#+\s*", "", md, flags=re.M)
    text = re.sub(r"^\s*(?:[-*]|\d+\.)\s+", "", text, flags=re.M)
    text = re.sub(r"^>\s*", "", text, flags=re.M)
    text = text.replace("**", "").replace("*", "")
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln if not ln or ln[-1] in ".!?:;" else ln + "." for ln in lines)


# ---------------------------------------------------------------------------
# NLP: entities -> countries
# ---------------------------------------------------------------------------
class PlaceNLP:
    """spaCy named entities resolved to ISO country codes, fully offline.

    Resolution order (recorded as `method`):
        spacy_country   'Indonesia', 'Türkiye'           country names + aliases
        spacy_demonym   'Japanese', 'Chilean'            NORP entities
        spacy_us_state  'California', 'Alaska'           -> US
        spacy_region    'Kuril Islands', 'Banda Sea'     seismic regions (usgs.Gazetteer)
        spacy_city      'Kathmandu', 'Kahramanmaraş'     largest city of that name
    Anything else is not counted as a place.
    """

    DEMONYMS = {"japanese": "JP", "turkish": "TR", "indonesian": "ID", "chinese": "CN",
                "nepalese": "NP", "nepali": "NP", "iranian": "IR", "mexican": "MX",
                "chilean": "CL", "peruvian": "PE", "filipino": "PH", "philippine": "PH",
                "italian": "IT", "greek": "GR", "haitian": "HT", "ecuadorian": "EC",
                "pakistani": "PK", "indian": "IN", "afghan": "AF", "american": "US",
                "taiwanese": "TW", "papua new guinean": "PG", "new zealand": "NZ",
                "syrian": "SY", "moroccan": "MA", "croatian": "HR", "albanian": "AL",
                "guatemalan": "GT", "colombian": "CO", "salvadoran": "SV", "bangladeshi": "BD",
                "burmese": "MM", "myanmar": "MM", "vanuatuan": "VU", "tongan": "TO",
                "fijian": "FJ", "icelandic": "IS", "russian": "RU", "algerian": "DZ"}
    EXTRA = {"u.s.": "US", "us": "US", "usa": "US", "united states of america": "US",
             "uk": "GB", "britain": "GB", "south korea": "KR", "north korea": "KP",
             "drc": "CD", "dr congo": "CD", "the philippines": "PH"}

    def __init__(self):
        """Load spaCy (entity recognizer only) and the gazetteer data."""
        import geonamescache
        import spacy

        from usgs import Gazetteer
        self.gaz = Gazetteer()
        self.nlp = spacy.load(C.SPACY_MODEL)
        self.nlp.max_length = max(self.nlp.max_length, 3_000_000)
        self.keep = [p for p in ("tok2vec", "ner") if p in self.nlp.pipe_names]
        cities: dict[str, tuple[int, str]] = {}
        for c in geonamescache.GeonamesCache().get_cities().values():
            key = c["name"].lower()
            if key not in cities or c["population"] > cities[key][0]:
                cities[key] = (c["population"], c["countrycode"])
        self.cities = {k: v[1] for k, v in cities.items()}

    def resolve(self, text: str, label: str) -> tuple[str | None, str | None]:
        """(ISO code, method) for one entity, or (None, None)."""
        t = re.sub(r"^the\s+", "", text.strip().lower()).strip(" .,'")
        if label == "NORP":
            iso = self.DEMONYMS.get(t)
            return (iso, "spacy_demonym") if iso else (None, None)
        if t in self.gaz.name_to_iso or t in self.EXTRA:
            return self.gaz.name_to_iso.get(t) or self.EXTRA[t], "spacy_country"
        if t in self.gaz.us_states and len(t) > 2:
            return "US", "spacy_us_state"
        for region, iso in self.gaz.REGIONS.items():
            if region in t:
                return iso, "spacy_region"
        if t in self.cities:
            return self.cities[t], "spacy_city"
        return None, None

    # Seismology abbreviations the small model often mistakes for organisations.
    NOT_ORGS = {"mw", "mww", "ms", "mb", "ml", "md", "mmi", "utc", "km", "mi"}

    def analyse(self, text: str) -> tuple[list[tuple], Counter, Counter]:
        """Run NER once. Returns (places rows, organisation counts, entity-label counts).

        An ORG entity that resolves to a place (the model sometimes tags a city
        like 'Kahramanmaraş' as an organisation) is counted as a place instead;
        magnitude-scale abbreviations ('Mw', 'MMI') are ignored.
        """
        with self.nlp.select_pipes(enable=self.keep):
            doc = self.nlp(text)
        places: Counter = Counter()
        orgs: Counter = Counter()
        labels: Counter = Counter()
        for ent in doc.ents:
            labels[ent.label_] += 1
            if ent.label_ in ("GPE", "LOC", "NORP"):
                iso, method = self.resolve(ent.text, ent.label_)
                if iso:
                    places[(iso, method)] += 1
            elif ent.label_ == "ORG":
                name = " ".join(ent.text.split())
                if name.lower() in self.NOT_ORGS or len(name) < 2:
                    continue
                iso, method = self.resolve(name, "GPE")
                if iso:
                    places[(iso, method)] += 1
                else:
                    orgs[name] += 1
        rows = [(iso, self.gaz.name(iso), n, method) for (iso, method), n in places.items()]
        return rows, orgs, labels


# ---------------------------------------------------------------------------
# Fetch
# ---------------------------------------------------------------------------
def fetch_robots(client: WikiClient, con, batch_id: str, refresh: bool) -> str:
    """Fetch robots.txt, keep it as evidence and record what it says about our endpoint.

    robots.txt is written for crawlers of article pages. API use is governed by
    Wikimedia's API policy (User-Agent policy, Robot policy, API etiquette), which
    we follow; the robots result is recorded for the report either way.
    """
    if catalog.current_partition_files(con, DATASET, "archive", "reference", "robots") and not refresh:
        return "skipped"
    try:
        resp = client.raw(C.WIKI_ROBOTS_URL)
    except requests.RequestException as e:
        return f"unreachable ({type(e).__name__})"
    allowed = None
    if resp.status_code == 200:
        rp = RobotFileParser()
        rp.parse(resp.text.splitlines())
        allowed = rp.can_fetch(C.USER_AGENT, C.WIKI_PAGE_URL.format(title=page_title(2023)))
    lp, meta = zones.land(DATASET, batch_id, f"wikipedia_robots_{zones.stamp()}.txt", resp.content,
                          {"source_url": resp.url, "fetched_at": zones.now_utc()})
    info = C.DATASETS[DATASET]
    with con:
        catalog.supersede_partition(con, DATASET, "archive", "reference", "robots")
        dest, meta = zones.archive(lp, meta, "reference=robots")
        catalog.register_file(con, record=dict(
            dataset=DATASET, domain=info["domain"], data_class=info["data_class"], zone="archive",
            path=zones.rel(dest), partition_key="reference", partition_value="robots",
            raw_format="txt", stored_format="txt.gz", raw_bytes=meta["raw_bytes"],
            stored_bytes=meta["archive_bytes"], sha256=meta["sha256"], version=zones.stamp(),
            is_current=1, batch_id=batch_id, source_url=meta["source_url"],
            fetched_at=meta["fetched_at"]),
            tags=[("kind", "robots", None), ("http_status", str(resp.status_code), None),
                  ("rest_api_allowed_by_robots", str(allowed), None)])
    zones.clear_landing(lp)
    return f"HTTP {resp.status_code}, REST path allowed by robots.txt: {allowed}"


def fetch_year(client: WikiClient, con, batch_id: str, year: int, refresh: bool) -> dict:
    """Fetch one year's page -> validate -> land -> archive -> register (raw zone only)."""
    if catalog.current_files(con, DATASET, "archive", year) and not refresh:
        return {"year": year, "status": "skipped"}
    title = page_title(year)
    try:
        body, url, headers = client.page_html(title, str(year))
        soup = check_html(body, headers.get("Content-Type"), year)
    except (PayloadError, requests.RequestException) as e:
        return {"year": year, "status": "failed", "reason": f"{type(e).__name__}: {str(e)[:120]}"}
    meta_page = page_meta(soup, body)
    version = zones.stamp()
    lp, meta = zones.land(DATASET, batch_id, f"wikipedia_{year}_{version}.html", body,
                          {"source_url": url, "title": title, "response_headers": headers,
                           "fetched_at": zones.now_utc(), **meta_page})
    info = C.DATASETS[DATASET]
    with con:
        catalog.supersede(con, DATASET, "archive", year)
        dest, meta = zones.archive(lp, meta, f"year={year}")
        catalog.register_file(con, record=dict(
            dataset=DATASET, domain=info["domain"], data_class=info["data_class"], zone="archive",
            path=zones.rel(dest), partition_key="year", partition_value=str(year),
            raw_format="html", stored_format="html.gz", year=year,
            time_min=f"{year}-01-01T00:00:00", time_max=f"{year}-12-31T23:59:59",
            raw_bytes=meta["raw_bytes"], stored_bytes=meta["archive_bytes"],
            sha256=meta["sha256"], version=version, is_current=1, batch_id=batch_id,
            source_url=url, fetched_at=meta["fetched_at"]),
            tags=[("kind", "page", None), ("title", meta_page["title"], None),
                  ("page_id", str(meta_page["page_id"]), None),
                  ("revision_id", str(meta_page["revision_id"]), None),
                  ("etag", headers.get("ETag"), None), ("year_method", "url", None)])
    zones.clear_landing(lp)
    return {"year": year, "status": "fetched", "raw_bytes": meta["raw_bytes"]}


# ---------------------------------------------------------------------------
# Curate (pass 1: per page) and keywords (pass 2: across pages)
# ---------------------------------------------------------------------------
def write_parquet(df: pd.DataFrame, path, schema: pa.Schema | None = None) -> pa.Table:
    """zstd Parquet via a temp file; with `schema`, columns are cast to that fixed schema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if schema is not None:
        df = df.reindex(columns=schema.names)
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp, compression=C.PARQUET_COMPRESSION,
                   compression_level=C.PARQUET_COMPRESSION_LEVEL)
    tmp.replace(path)
    return table


def _describe(table: pa.Table) -> list[tuple]:
    """file_columns rows."""
    return [(f.name, str(f.type), table.column(f.name).null_count) for f in table.schema]


def _record(dataset, path, year, src, rows, cols, kind_format, nbytes=None):
    """Layer-1 `files` record for a curated file derived from one archived page."""
    info = C.DATASETS[dataset]
    return dict(dataset=dataset, domain=info["domain"], data_class=info["data_class"],
                zone="curated", path=zones.rel(path), partition_key="year",
                partition_value=str(year), raw_format="html", stored_format=kind_format,
                year=year, time_min=f"{year}-01-01T00:00:00", time_max=f"{year}-12-31T23:59:59",
                raw_bytes=src["raw_bytes"], stored_bytes=nbytes or path.stat().st_size,
                row_count=rows, column_count=cols, version=TRANSFORM_VERSION, is_current=1,
                batch_id=src["batch_id"], source_url=src["source_url"], fetched_at=src["fetched_at"])


def curate_year(con, nlp: PlaceNLP, year: int) -> dict:
    """Archived page -> events table, raw tables, Markdown text + all metadata. No API calls."""
    files = catalog.current_files(con, DATASET, "archive", year)
    if not files:
        raise FileNotFoundError(f"no archived page for {year}")
    src = files[0]
    body = zones.read_archived(zones.lake_path(src["path"]))
    soup = BeautifulSoup(body, "lxml")
    meta_page = page_meta(soup, body)
    title = (meta_page["title"] or page_title(year)).replace("_", " ")
    part = f"year={year}"

    # 1) tables -> structured (only when WIKI_EXTRACT_TABLES is on; otherwise just counted)
    table_count = len(soup.select("table.wikitable"))
    tables = extract_tables(soup) if C.WIKI_EXTRACT_TABLES else []
    events, rejects = standardise(tables, year, nlp.gaz) if tables else (pd.DataFrame(), pd.DataFrame())
    raw_tables = tables_long(tables)

    # 2) prose -> Markdown sections
    sections, list_count = to_markdown(strip_noise(soup))
    doc_id = hashlib.sha1(title.encode()).hexdigest()[:16]
    text_df = pd.DataFrame([{"doc_id": doc_id, "title": title, "year": year,
                             "section_index": s["index"], "level": s["level"],
                             "heading": s["heading"], "text_md": s["text_md"],
                             "word_count": len(plain(s["text_md"]).split())} for s in sections])
    full_md = f"# {title}\n\n" + "\n\n".join(s["text_md"] for s in sections)
    text = plain(full_md)

    # 3) NLP metadata
    places, orgs, labels = nlp.analyse(text)

    out_text = C.CURATED / DATASET / part / f"{DATASET}_{year}.parquet"
    out_md = C.CURATED / DATASET / part / f"{DATASET}_{year}.md"
    out_tab = C.CURATED / DATASET / part / f"{DATASET}_{year}_tables.parquet"
    out_ev = C.CURATED / EVENTS / part / f"{EVENTS}_{year}.parquet"
    t_text = write_parquet(text_df, out_text, TEXT_SCHEMA)
    out_md.write_text(full_md, encoding="utf-8")
    t_tab = write_parquet(raw_tables, out_tab, TABLES_SCHEMA) if len(raw_tables) else None
    t_ev = write_parquet(events, out_ev, EVENTS_SCHEMA) if len(events) else None
    if len(rejects):
        write_parquet(rejects, C.REJECTS / EVENTS / part / f"{EVENTS}_{year}_rejects.parquet")

    strongest = events[events["table_kind"] == "strongest"].sort_values("magnitude", ascending=False) \
        if len(events) else events
    # With tables off there is no strongest-event row: those document fields stay empty.
    top = strongest.iloc[0] if len(strongest) else None
    with con:
        # text (the unstructured dataset)
        fid_text = catalog.register_file(
            con, _record(DATASET, out_text, year, src, len(text_df), t_text.num_columns, "parquet"),
            columns=_describe(t_text),
            stats=[("word_count", float(text_df["word_count"].min()),
                    float(text_df["word_count"].max()), None, None, 0)],
            tags=[("kind", "text", None), ("title", title, None),
                  ("revision_id", str(meta_page["revision_id"]), None),
                  ("sections", str(len(sections)), None), ("lists", str(list_count), None),
                  ("tables", str(table_count), None),
                  ("tables_extracted", str(C.WIKI_EXTRACT_TABLES), None)]
                 + [("entity_label", k, v) for k, v in labels.items()]
                 + [("org", k, v) for k, v in orgs.most_common(15)],
            places=places)
        catalog.add_lineage(con, fid_text, [src["file_id"]], "wiki.curate_year", TRANSFORM_VERSION)
        catalog.index_for_search(
            con, fid_text, DATASET, title,
            text + " " + " ".join(f"{p[1]}" for p in places if p[1]))
        fid_md = catalog.register_file(
            con, _record(DATASET, out_md, year, src, None, None, "md"),
            tags=[("kind", "markdown", None)])
        catalog.add_lineage(con, fid_md, [src["file_id"]], "wiki.curate_year", TRANSFORM_VERSION)
        if t_tab is not None:
            fid_tab = catalog.register_file(
                con, _record(DATASET, out_tab, year, src, len(raw_tables), t_tab.num_columns,
                             "parquet"),
                columns=_describe(t_tab), tags=[("kind", "tables", None)])
            catalog.add_lineage(con, fid_tab, [src["file_id"]], "wiki.curate_year",
                                TRANSFORM_VERSION)
        # tables seen in the raw page (an empty list when extraction is off)
        con.execute("DELETE FROM file_tables WHERE file_id = ?", (src["file_id"],))
        con.executemany("INSERT INTO file_tables VALUES (?,?,?,?,?,?,?)", [
            (src["file_id"], t["index"], f"{t['heading'] or ''} [{t['kind']}]", len(t["df"]),
             t["df"].shape[1], json.dumps(list(t["df"].columns)),
             zones.rel(out_ev) if t["kind"] in ("deadliest", "strongest", "monthly") and t_ev
             else zones.rel(out_tab)) for t in tables])
        # document-level metadata
        con.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        con.execute("INSERT INTO documents (doc_id, file_id, title, year, event_date, "
                    "event_date_method, magnitude, magnitude_method, word_count, section_count, "
                    "list_count) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (doc_id, fid_text, title, year,
                     None if top is None or pd.isna(top["date"]) else top["date"].date().isoformat(),
                     "strongest_table" if top is not None else None,
                     None if top is None else top["magnitude"],
                     "strongest_table" if top is not None else None,
                     int(text_df["word_count"].sum()), len(sections), list_count))
        # events (the structured dataset extracted from the page)
        if t_ev is not None:
            counts = events["country_code"].fillna("??").value_counts()
            ev_places = [(None if k == "??" else k, nlp.gaz.name(None if k == "??" else k),
                          int(n), "table_location") for k, n in counts.items()]
            fid_ev = catalog.register_file(
                con, _record(EVENTS, out_ev, year, src, len(events), t_ev.num_columns, "parquet")
                | {"rejected_rows": len(rejects)},
                columns=_describe(t_ev),
                stats=[(c, float(events[c].min()), float(events[c].max()), None, None,
                        int(events[c].isna().sum()))
                       for c in ("magnitude", "deaths_min", "deaths_max", "depth_km", "mmi")
                       if events[c].notna().any()]
                      + ([("date", None, None, events["date"].min().isoformat(),
                           events["date"].max().isoformat(), int(events["date"].isna().sum()))]
                         if events["date"].notna().any() else []),
                tags=[("kind", "events", None)]
                     + [("table_kind", k, int(v)) for k, v in events["table_kind"].value_counts().items()],
                places=ev_places)
            catalog.add_lineage(con, fid_ev, [src["file_id"]], "wiki.standardise", TRANSFORM_VERSION)
            catalog.index_for_search(
                con, fid_ev, EVENTS, f"Wikipedia earthquake tables {year}",
                " ".join(events["location"].dropna()) + " " + " ".join(events["event"].dropna()))
    return {"year": year, "sections": len(sections), "lists": list_count, "tables": table_count,
            "events": len(events), "rejected": len(rejects), "places": len(places),
            "bytes": out_text.stat().st_size + (out_ev.stat().st_size if t_ev else 0)}


def update_keywords(con) -> int:
    """Pass 2: TF-IDF across every current page; store the top terms per page.

    A word's weight depends on how rare it is across ALL pages, so adding one
    year changes every page's keywords: this is recomputed for the whole corpus
    each time (about a second for 20 pages).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = con.execute("SELECT d.doc_id, f.path FROM documents d JOIN files f "
                       "ON f.file_id = d.file_id WHERE f.dataset = ? AND f.is_current = 1",
                       (DATASET,)).fetchall()
    if len(docs) < 2:
        return 0
    texts = []
    for d in docs:
        df = pd.read_parquet(zones.lake_path(d["path"]), columns=["text_md"])
        texts.append(plain("\n".join(df["text_md"])))
    vec = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b",
                          max_df=0.8, sublinear_tf=True)
    X = vec.fit_transform(texts)
    terms = vec.get_feature_names_out()
    with con:
        con.execute("DELETE FROM doc_keywords WHERE doc_id IN "
                    f"({','.join('?' * len(docs))})", [d["doc_id"] for d in docs])
        for i, d in enumerate(docs):
            row = X[i].toarray().ravel()
            top = row.argsort()[::-1][:C.WIKI_TOP_KEYWORDS]
            con.executemany("INSERT INTO doc_keywords VALUES (?,?,?,?)",
                            [(d["doc_id"], terms[j], round(float(row[j]), 4), r)
                             for r, j in enumerate(top, start=1) if row[j] > 0])
    return len(docs)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
def parse_years(spec: str | None) -> list[int]:
    """'2023' | '2015-2017' | '2011,2015' -> list of years (default: config range)."""
    if not spec:
        return list(range(C.WIKI_FIRST_YEAR, C.WIKI_LAST_YEAR + 1))
    years: list[int] = []
    for chunk in spec.split(","):
        if "-" in chunk:
            a, b = (int(x) for x in chunk.split("-"))
            years += list(range(a, b + 1))
        else:
            years.append(int(chunk))
    return years


def _require_contact() -> bool:
    """Print how to fix a placeholder contact; True when fetching may go ahead."""
    if contact_ok():
        return True
    print("MINILAKE_CONTACT is not set. Wikimedia requires a real contact in the User-Agent.\n"
          "In PowerShell run:  $env:MINILAKE_CONTACT = \"your.real.address@gmail.com\"")
    return False


def cmd_plan(years: list[int]) -> int:
    """Contact check, robots.txt status and per-year archive status. No page download."""
    print(f"User-Agent: {C.USER_AGENT}")
    ok = _require_contact()
    con = catalog.connect()
    with WikiClient() as client:
        try:
            r = client.raw(C.WIKI_ROBOTS_URL)
            allowed = None
            if r.status_code == 200:
                rp = RobotFileParser()
                rp.parse(r.text.splitlines())
                allowed = rp.can_fetch(C.USER_AGENT, C.WIKI_PAGE_URL.format(title=page_title(2023)))
            print(f"robots.txt: HTTP {r.status_code}; REST path allowed by robots.txt: {allowed} "
                  "(API use is governed by Wikimedia's API / User-Agent policy)")
        except requests.RequestException as e:
            print(f"robots.txt: unreachable ({type(e).__name__})")
    print(f"\n{'year':<6}{'archived':<10}page")
    for y in years:
        have = "yes" if catalog.current_files(con, DATASET, "archive", y) else "no"
        print(f"{y:<6}{have:<10}{C.WIKI_PAGE_URL.format(title=page_title(y))}")
    return 0 if ok else 1


def cmd_ingest(years: list[int], refresh: bool) -> int:
    """robots -> fetch pages -> curate each -> keywords across pages. Returns exit code."""
    if not _require_contact():
        return 1
    con = catalog.connect()
    with con:
        catalog.upsert_dataset(con, DATASET)
        if C.WIKI_EXTRACT_TABLES:
            catalog.upsert_dataset(con, EVENTS)
    batch_id = f"{DATASET}-{zones.stamp()}"
    started = zones.now_utc()
    results = []
    with WikiClient() as client:
        print(f"robots.txt: {fetch_robots(client, con, batch_id, refresh)}")
        bar = tqdm(years, desc="Wikipedia", unit="page")
        for y in bar:
            bar.set_postfix_str(str(y))
            results.append(fetch_year(client, con, batch_id, y, refresh))
            if results[-1]["status"] == "failed":
                tqdm.write(f"  {y}: FAILED - {results[-1]['reason']}")
    fetched = [r for r in results if r["status"] == "fetched"]
    failed = [r for r in results if r["status"] == "failed"]
    skipped = [r for r in results if r["status"] == "skipped"]
    curated = []
    if fetched:
        print("loading spaCy ...")
        nlp = PlaceNLP()
        for r in tqdm(fetched, desc="curate", unit="page"):
            curated.append(curate_year(con, nlp, r["year"]))
        print(f"keywords recomputed for {update_keywords(con)} pages")
    raw = sum(r["raw_bytes"] for r in fetched)
    status = "failed" if failed and not fetched else "partial" if failed else "success"
    with con:
        catalog.record_batch(con, batch_id=batch_id, dataset=DATASET, started_at=started,
                             finished_at=zones.now_utc(), files_fetched=len(fetched),
                             files_skipped=len(skipped), files_failed=len(failed), raw_bytes=raw,
                             parameters=json.dumps({"years": years, "refresh": refresh}),
                             status=status)
    print(f"\n{DATASET}: {len(years)} pages | {len(fetched)} fetched | {len(skipped)} skipped | "
          f"{len(failed)} failed")
    if curated:
        line = (f"{sum(c['sections'] for c in curated)} sections | "
                f"{sum(c['lists'] for c in curated)} lists | {sum(c['tables'] for c in curated)} tables")
        if C.WIKI_EXTRACT_TABLES:
            line += (f" -> {sum(c['events'] for c in curated)} events "
                     f"({sum(c['rejected'] for c in curated)} rejected rows)")
        else:
            line += " (dropped from text, not extracted)"
        print(line)
        print(f"raw HTML {raw / 1e6:.2f} MB -> curated {sum(c['bytes'] for c in curated) / 1e6:.2f} MB "
              f"({raw / max(sum(c['bytes'] for c in curated), 1):.1f}x smaller) | batch {batch_id} ({status})")
    if failed:
        print("rerun the same command to retry the failed years (finished years are skipped)")
    return 1 if failed else 0


def cmd_recurate(years: list[int]) -> None:
    """Rebuild curated text, events and metadata from the archive only."""
    con = catalog.connect()
    nlp = PlaceNLP()
    done = 0
    for y in tqdm(years, desc="recurate", unit="page"):
        if catalog.current_files(con, DATASET, "archive", y):
            curate_year(con, nlp, y)
            done += 1
    print(f"curated rebuilt for {done} pages; keywords recomputed for {update_keywords(con)} pages")


def main() -> int:
    """Command-line entry point: plan | ingest | recurate."""
    ap = argparse.ArgumentParser(description="Wikipedia yearly earthquake lists -> MiniLake")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, text in (("plan", "contact + robots check, archive status, no download"),
                       ("ingest", "fetch, archive, curate and catalogue"),
                       ("recurate", "rebuild curated from archive")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--years", help="e.g. 2023 | 2005-2024 | 2011,2015 (default: all)")
        if name == "ingest":
            p.add_argument("--refresh", action="store_true",
                           help="re-fetch even if archived (old version kept)")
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