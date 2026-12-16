"""MiniLake environment sanity check.

Imports every main package and runs a tiny real task with each one,
so a broken install shows up here rather than halfway through ingestion.

Usage (from the project root, e.g. D:\\MiniLake):
    uv run python src/sanity_check.py              # offline checks only
    uv run python src/sanity_check.py --network    # also ping the three APIs
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
import traceback
from pathlib import Path

RESULTS: list[tuple[str, bool, str, float]] = []


def check(name: str):
    """Decorator: run the check, record PASS/FAIL, never stop the whole script."""
    def wrap(fn):
        t0 = time.perf_counter()
        try:
            detail = fn() or ""
            RESULTS.append((name, True, detail, time.perf_counter() - t0))
        except Exception as e:  # noqa: BLE001 - we want every failure reported
            msg = f"{type(e).__name__}: {e}"
            if "--verbose" in sys.argv:
                msg += "\n" + traceback.format_exc()
            RESULTS.append((name, False, msg, time.perf_counter() - t0))
        return fn
    return wrap


TMP = Path(tempfile.mkdtemp(prefix="minilake_check_"))


def run_offline() -> None:
    @check("python")
    def _():
        v = sys.version_info
        assert v >= (3, 11), f"need Python 3.11+, found {v.major}.{v.minor}"
        return f"{v.major}.{v.minor}.{v.micro}"

    @check("requests + urllib3 Retry")
    def _():
        import requests
        import urllib3
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        s = requests.Session()
        s.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                                                          status_forcelist=(429, 500, 502, 503))))
        return f"requests {requests.__version__}, urllib3 {urllib3.__version__}"

    @check("pandas")
    def _():
        import pandas as pd
        df = pd.DataFrame({"t": ["2024-05-01T13:00", "2024-05-01T14:00"], "temp": ["38.5", "39.1"]})
        df["t"] = pd.to_datetime(df["t"], format="%Y-%m-%dT%H:%M")
        df["temp"] = pd.to_numeric(df["temp"])
        assert df["temp"].max() == 39.1 and str(df["t"].dtype).startswith("datetime64")
        return f"{pd.__version__} (type casting ok)"

    @check("pyarrow -> Parquet")
    def _():
        import pyarrow as pa
        import pyarrow.parquet as pq
        t = pa.table({"mag": [6.1, 7.3, 5.2], "place": ["A", "B", "C"]})
        p = TMP / "test.parquet"
        pq.write_table(t, p, compression="zstd")
        md = pq.ParquetFile(p).metadata
        stats = md.row_group(0).column(0).statistics
        assert (stats.min, stats.max) == (5.2, 7.3)
        return f"{pa.__version__} (zstd write + footer min/max stats ok)"

    @check("duckdb (SQL over Parquet + gzip CSV)")
    def _():
        import gzip
        import duckdb
        csv = TMP / "test.csv.gz"
        with gzip.open(csv, "wt") as f:
            f.write("time,mag\n2023-02-06T01:17:34Z,7.8\n2023-02-06T10:24:49Z,7.5\n")
        con = duckdb.connect()
        n = con.execute(f"SELECT count(*) FROM read_csv('{csv.as_posix()}')").fetchone()[0]
        m = con.execute(f"SELECT max(mag) FROM read_parquet('{(TMP / 'test.parquet').as_posix()}')").fetchone()[0]
        assert n == 2 and m == 7.3
        return f"{duckdb.__version__}"

    @check("beautifulsoup4 + lxml")
    def _():
        import bs4
        from bs4 import BeautifulSoup
        html = ("<html><body><table class='infobox'><tr><th>Magnitude</th><td>7.8 Mw</td></tr></table>"
                "<p>A strong earthquake<sup class='reference'>[1]</sup> struck.</p></body></html>")
        soup = BeautifulSoup(html, "lxml")
        for s in soup.select("sup.reference"):
            s.decompose()
        assert soup.find("th").text == "Magnitude"
        assert soup.find("p").get_text() == "A strong earthquake struck."
        return f"bs4 {bs4.__version__} with lxml parser"

    @check("spaCy + en_core_web_sm (NER)")
    def _():
        import spacy
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("A magnitude 9.1 earthquake struck off Sumatra, Indonesia on "
                  "26 December 2004, according to the USGS.")
        ents = {(e.text, e.label_) for e in doc.ents}
        labels = {lbl for _, lbl in ents}
        assert "GPE" in labels and "DATE" in labels, f"unexpected entities: {ents}"
        return f"spacy {spacy.__version__}, model {nlp.meta['version']}: " + \
            ", ".join(f"{t}/{l}" for t, l in sorted(ents))

    @check("dateparser")
    def _():
        import dateparser
        cfg = {"PREFER_DAY_OF_MONTH": "first"}
        got = {s: dateparser.parse(s, settings=cfg).date().isoformat()
               for s in ["26 December 2004", "February 6, 2023", "March 2015"]}
        assert got == {"26 December 2004": "2004-12-26", "February 6, 2023": "2023-02-06",
                       "March 2015": "2015-03-01"}, got
        return "dates normalised ok"

    @check("scikit-learn (TF-IDF)")
    def _():
        import sklearn
        from sklearn.feature_extraction.text import TfidfVectorizer
        docs = ["earthquake tsunami coast tsunami warning",
                "earthquake liquefaction buildings liquefaction soil",
                "earthquake megathrust fault megathrust rupture"]
        v = TfidfVectorizer(stop_words="english")
        X = v.fit_transform(docs).toarray()
        terms = v.get_feature_names_out()
        top = [terms[row.argmax()] for row in X]
        assert top == ["tsunami", "liquefaction", "megathrust"], top
        return f"{sklearn.__version__} (top terms: {', '.join(top)})"

    @check("h3 (spatial cells)")
    def _():
        import h3
        cell = h3.latlng_to_cell(35.68, 139.69, 3)       # Tokyo
        lat, lng = h3.cell_to_latlng(cell)
        assert abs(lat - 35.68) < 2 and abs(lng - 139.69) < 2
        return f"{h3.__version__} (Tokyo -> {cell})"

    @check("geonamescache (offline gazetteer)")
    def _():
        import geonamescache
        gc = geonamescache.GeonamesCache()
        hits = gc.search_cities("Kathmandu")
        assert hits and hits[0]["countrycode"] == "NP"
        return f"{len(gc.get_cities()):,} cities, {len(gc.get_countries())} countries"

    @check("zoneinfo / tzdata (time zones)")
    def _():
        from datetime import datetime
        from zoneinfo import ZoneInfo
        local = datetime(2024, 5, 1, 13, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
        utc = local.astimezone(ZoneInfo("UTC"))
        assert (utc.hour, utc.minute) == (7, 30)
        return "Asia/Kolkata 13:00 -> 07:30 UTC"

    @check("matplotlib (headless plot)")
    def _():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots()
        ax.plot([1, 10, 100], [5, 50, 500])
        ax.set_xscale("log")
        out = TMP / "plot.png"
        fig.savefig(out)
        plt.close(fig)
        assert out.stat().st_size > 1000
        return f"{matplotlib.__version__}"

    @check("tqdm")
    def _():
        import tqdm
        total = sum(1 for _ in tqdm.tqdm(range(1000), disable=True))
        assert total == 1000
        return f"{tqdm.__version__}"


def run_network() -> None:
    import requests
    headers = {"User-Agent": "MiniLake/0.1 (student data-lake project; sanity check)"}
    targets = {
        "API: USGS (CSV source)":
            "https://earthquake.usgs.gov/fdsnws/event/1/count?format=geojson"
            "&starttime=2023-01-01&endtime=2023-01-31&minmagnitude=2.5",
        "API: Open-Meteo (JSON source)":
            "https://archive-api.open-meteo.com/v1/archive?latitude=13.08&longitude=80.27"
            "&start_date=2024-05-01&end_date=2024-05-01&hourly=temperature_2m",
        "API: Wikipedia (HTML source)":
            "https://en.wikipedia.org/w/rest.php/v1/page/List_of_earthquakes_in_2023/bare",
    }
    for name, url in targets.items():
        @check(name)
        def _(url=url):
            r = requests.get(url, headers=headers, timeout=30)
            r.raise_for_status()
            return f"HTTP {r.status_code}, {len(r.content):,} bytes"


def main() -> int:
    ap = argparse.ArgumentParser(description="MiniLake environment sanity check")
    ap.add_argument("--network", action="store_true", help="also check the three source APIs")
    ap.add_argument("--verbose", action="store_true", help="print tracebacks for failures")
    args = ap.parse_args()

    print("MiniLake sanity check\n" + "=" * 72)
    run_offline()
    if args.network:
        run_network()

    width = max(len(n) for n, *_ in RESULTS)
    for name, ok, detail, secs in RESULTS:
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<{width}}  {secs:5.2f}s  {detail}")

    failed = [n for n, ok, *_ in RESULTS if not ok]
    print("=" * 72)
    if failed:
        print(f"{len(failed)} check(s) FAILED: {', '.join(failed)}")
        print("Re-run with --verbose for full tracebacks.")
        return 1
    print(f"All {len(RESULTS)} checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())