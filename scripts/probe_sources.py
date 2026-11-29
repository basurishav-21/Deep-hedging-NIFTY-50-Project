"""Step 1.0: check which free data sources work from this computer, before downloading years.

For a handful of sample dates it tries:
  * NSE "all indices daily close" files (NIFTY 50 and India VIX closes);
  * NSE F&O daily files in the old format (until mid-2024) and the new UDiFF format;
  * Yahoo Finance (^NSEI, ^INDIAVIX) through the yfinance library, as an independent second source.
Each NSE file is tried directly and, if that fails, again after first visiting nseindia.com
(some reports say the file server wants the cookies that visit sets).

Every response is saved to data/raw/probe/ (ignored by Git) so the formats can be inspected.
Run from the project folder:   python scripts/probe_sources.py
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import requests

OUT = Path("data/raw/probe")
UA = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
    "Accept": "*/*",
}
# trading days chosen to cover the start of our window, the old/new format switch
# (NSE moved F&O files to UDiFF in July 2024) and a recent day
DATES = [
    dt.date(2010, 1, 4),
    dt.date(2018, 6, 1),
    dt.date(2024, 7, 5),
    dt.date(2024, 7, 8),
    dt.date(2026, 11, 27),
]


def urls(d: dt.date) -> dict[str, list[str]]:
    mon = d.strftime("%b").upper()
    return {
        "index_close": [
            f"https://nsearchives.nseindia.com/content/indices/ind_close_all_{d:%d%m%Y}.csv",
            f"https://archives.nseindia.com/content/indices/ind_close_all_{d:%d%m%Y}.csv",
        ],
        "fo_old": [
            f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip",
            f"https://archives.nseindia.com/content/historical/DERIVATIVES/{d:%Y}/{mon}/fo{d:%d}{mon}{d:%Y}bhav.csv.zip",
        ],
        "fo_udiff": [
            f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{d:%Y%m%d}_F_0000.csv.zip",
        ],
    }


def first_line(content: bytes, url: str) -> str:
    try:
        if url.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(content)) as z:
                content = z.read(z.namelist()[0])
        return content.decode("utf-8", "replace").splitlines()[0][:110]
    except Exception as exc:  # report, don't crash: this is a probe
        return f"(could not read: {exc.__class__.__name__})"


def fetch(session: requests.Session, url: str) -> tuple[int | str, bytes]:
    try:
        r = session.get(url, headers=UA, timeout=20)
        return r.status_code, r.content
    except requests.RequestException as exc:
        return exc.__class__.__name__, b""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    plain = requests.Session()
    primed = requests.Session()
    status, _ = fetch(primed, "https://www.nseindia.com/")
    print(f"visit nseindia.com for cookies: {status}\n")

    for d in DATES:
        print(f"== {d:%a %d %b %Y}")
        for kind, candidates in urls(d).items():
            result = "no file (404 is normal for formats not yet / no longer published)"
            for url in candidates:
                for label, session in [("direct", plain), ("with cookies", primed)]:
                    code, body = fetch(session, url)
                    if code == 200 and body:
                        name = url.rsplit("/", 1)[-1]
                        (OUT / name).write_bytes(body)
                        host = url.split("/")[2]
                        result = (
                            f"OK {label}, {host}, {len(body):,} bytes | {first_line(body, url)}"
                        )
                        break
                    result = f"failed ({code})" if code != 404 else result
                if result.startswith("OK"):
                    break
            print(f"   {kind:<12} {result}")
        print()

    try:
        import yfinance as yf

        for ticker in ["^NSEI", "^INDIAVIX"]:
            df = yf.download(ticker, start="2009-12-01", progress=False, auto_adjust=False)
            if len(df):
                first, last = df.index[0].date(), df.index[-1].date()
                print(f"yahoo {ticker:<10} OK, {len(df):,} rows, {first} to {last}")
                df.to_csv(OUT / f"yahoo_{ticker.strip('^')}.csv")
            else:
                print(f"yahoo {ticker:<10} returned no rows")
    except ImportError:
        print('yahoo: yfinance not installed (pip install -e ".[data]")')
    except Exception as exc:
        print(f"yahoo: failed ({exc.__class__.__name__}: {exc})")

    print(f"\nSaved responses in {OUT.resolve()}")


if __name__ == "__main__":
    main()
