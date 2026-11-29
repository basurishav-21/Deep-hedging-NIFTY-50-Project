"""Steps 1.1-1.3: download NSE daily files and Yahoo Finance series.

Design, for a ~4,000-day download from a public server:
* resumable: a file already on disk is never fetched again;
* remembers non-trading days: a 404 (weekend, holiday, or a format not yet published) is
  recorded in ``missing.txt`` so reruns skip it;
* polite: a short pause between requests and a few retries with back-off on errors;
* a file the parser cannot read is kept in ``unparsed/`` with the reason, and the download
  carries on (counted as ``parse_errors``);
* F&O files are reduced on arrival to the NIFTY index-futures rows (a few hundred bytes
  instead of up to 1 MB), so the whole history fits in a few MB.

URL patterns were confirmed on the user's laptop by scripts/probe_sources.py (30 Nov 2026).
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import requests

from ndh.data.parsers import parse_fo_old, parse_fo_udiff

NSE = "https://nsearchives.nseindia.com"
UDIFF_START = dt.date(2024, 7, 5)  # first day of UDiFF F&O files (both formats exist that day)
OLD_FO_END = dt.date(2024, 7, 5)  # last day of old-format F&O files
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "*/*",
}


def index_close_url(d: dt.date) -> str:
    return f"{NSE}/content/indices/ind_close_all_{d:%d%m%Y}.csv"


def fo_old_url(d: dt.date) -> str:
    mon = d.strftime("%b").upper()
    return f"{NSE}/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip"


def fo_udiff_url(d: dt.date) -> str:
    return f"{NSE}/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip"


def weekdays(start: dt.date, end: dt.date) -> Iterable[dt.date]:
    d = start
    while d <= end:
        if d.weekday() < 5:
            yield d
        d += dt.timedelta(days=1)


Fetcher = Callable[[str], tuple[int, bytes]]


def http_fetcher(pause: float = 0.25, retries: int = 3) -> Fetcher:
    """GET with a browser-like header, a pause between requests and retries on errors."""
    session = requests.Session()

    def fetch(url: str) -> tuple[int, bytes]:
        for attempt in range(retries):
            time.sleep(pause * (1 + 2 * attempt))
            try:
                r = session.get(url, headers=HEADERS, timeout=30)
            except requests.RequestException:
                continue
            if r.status_code in (200, 404):
                return r.status_code, r.content
        return -1, b""

    return fetch


class DailyStore:
    """One folder per data kind: a file per available day plus ``missing.txt``."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.missing_file = self.folder / "missing.txt"
        self.missing = set()
        if self.missing_file.exists():
            self.missing = {dt.date.fromisoformat(s) for s in self.missing_file.read_text().split()}

    def path(self, d: dt.date) -> Path:
        return self.folder / f"{d.isoformat()}.csv"

    def known(self, d: dt.date) -> bool:
        return d in self.missing or self.path(d).exists()

    def keep_unparsed(self, d: dt.date, body: bytes, exc: Exception) -> None:
        """Save a file the parser could not read (for inspection) and log why. Not marked
        known, so after a parser fix the next run downloads and parses it again."""
        folder = self.folder / "unparsed"
        folder.mkdir(exist_ok=True)
        (folder / f"{d.isoformat()}.raw").write_bytes(body)
        with (folder / "errors.txt").open("a") as f:
            f.write(f"{d.isoformat()}: {exc.__class__.__name__}: {exc}\n")

    def mark_missing(self, d: dt.date) -> None:
        self.missing.add(d)
        with self.missing_file.open("a") as f:
            f.write(f"{d.isoformat()}\n")


def download_daily(
    kind: str,
    days: Iterable[dt.date],
    store: DailyStore,
    fetch: Fetcher,
    progress: Callable[[Iterable], Iterable] = lambda x: x,
) -> dict[str, int]:
    """Download one kind of daily file for ``days``. Returns counts of what happened."""
    url_of = {"index_close": index_close_url, "fo_old": fo_old_url, "fo_udiff": fo_udiff_url}[kind]
    counts = {"saved": 0, "missing": 0, "skipped": 0, "errors": 0, "parse_errors": 0}
    for d in progress(list(days)):
        if store.known(d):
            counts["skipped"] += 1
            continue
        status, body = fetch(url_of(d))
        if status == 404:
            store.mark_missing(d)
            counts["missing"] += 1
        elif status == 200 and body:
            if kind == "index_close":
                store.path(d).write_bytes(body)
                counts["saved"] += 1
                continue
            parser = parse_fo_old if kind == "fo_old" else parse_fo_udiff
            try:  # keep only the NIFTY index-futures rows
                parser(body).to_csv(store.path(d), index=False)
                counts["saved"] += 1
            except Exception as exc:  # one odd file must not stop a 4,000-day download
                store.keep_unparsed(d, body, exc)
                counts["parse_errors"] += 1
        else:
            counts["errors"] += 1  # not recorded: retried on the next run
    return counts


def find_first_available(
    url_of: Callable[[dt.date], str],
    fetch: Fetcher,
    start: dt.date,
    end: dt.date,
    probe_days: int = 7,
) -> dt.date | None:
    """Binary search, by month, for the first month in which a daily file series exists.

    A month "has data" if any of its first ``probe_days`` weekdays returns 200 (one day
    alone could be a holiday). Assumes the series, once started, continues. Returns the
    first day of that month, or None.
    """

    def month_has_data(year: int, month: int) -> bool:
        d = dt.date(year, month, 1)
        tried = 0
        while tried < probe_days and d.month == month:
            if d.weekday() < 5:
                tried += 1
                if fetch(url_of(d))[0] == 200:
                    return True
            d += dt.timedelta(days=1)
        return False

    months = [(y, m) for y in range(start.year, end.year + 1) for m in range(1, 13)]
    months = [ym for ym in months if dt.date(*ym, 1) >= start.replace(day=1)]
    months = [ym for ym in months if dt.date(*ym, 1) <= end]
    lo, hi = 0, len(months) - 1
    if not month_has_data(*months[hi]):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if month_has_data(*months[mid]):
            hi = mid
        else:
            lo = mid + 1
    return dt.date(*months[lo], 1)


def download_yahoo(folder: Path, start: dt.date, end: dt.date) -> dict[str, int]:
    """Second, independent source: Yahoo Finance daily closes for NIFTY 50 and India VIX."""
    import yfinance as yf

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows = {}
    for name, ticker in [("nifty", "^NSEI"), ("vix", "^INDIAVIX")]:
        df = yf.download(
            ticker,
            start=start.isoformat(),
            end=(end + dt.timedelta(days=1)).isoformat(),
            progress=False,
            auto_adjust=False,
        )
        df.to_csv(folder / f"{name}.csv")
        rows[name] = len(df)
    return rows
