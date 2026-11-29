"""Step 1.1-1.3: turn NSE's daily files into tidy tables.

Three NSE formats (checked against real files by scripts/probe_sources.py):

* ``ind_close_all_DDMMYYYY.csv``: every NSE index's daily OHLC. NIFTY 50 appears as
  "Nifty 50" (older files may say "CNX Nifty" or "S&P CNX Nifty"); India VIX as "India VIX".
* F&O bhavcopy, OLD format ``foDDMONYYYYbhav.csv.zip`` (until 5 Jul 2024): NIFTY index
  futures are rows with INSTRUMENT == FUTIDX and SYMBOL == NIFTY. No lot size column.
* F&O bhavcopy, UDiFF format ``BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip`` (from 5 Jul
  2024): rows with FinInstrmTp == IDF and TckrSymb == NIFTY; also carries the spot close
  (UndrlygPric) and the lot size (NewBrdLotQty).

Both F&O parsers return the same columns, so the two eras join seamlessly.
"""

from __future__ import annotations

import io
import zipfile

import pandas as pd

FUTURES_COLUMNS = [
    "date",
    "expiry",
    "open",
    "high",
    "low",
    "close",
    "settle",
    "contracts",
    "open_interest",
    "underlying",
    "lot_size",
]
NIFTY_NAMES = {"nifty 50", "cnx nifty", "s&p cnx nifty"}
VIX_NAMES = {"india vix"}


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Read a CSV, unzipping first if needed (NSE F&O files are single-file zips)."""
    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            content = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(content), dtype=str, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    return df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]


def parse_nse_dates(series: pd.Series) -> pd.Series:
    """NSE dates like "04-JAN-2010" or "28-Jan-2010", and in some 2012 files "14-May-12"
    (two-digit year). Tries each known style in turn; any value left unread is an error."""
    s = series.astype(str).str.strip()
    out = pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")
    for fmt in ["%d-%b-%y", "%Y-%m-%d", "%d-%m-%Y"]:
        missing = out.isna()
        if not missing.any():
            break
        out[missing] = pd.to_datetime(s[missing], format=fmt, errors="coerce")
    if out.isna().any():
        bad = s[out.isna()].unique()[:5].tolist()
        raise ValueError(f"unrecognised NSE date format: {bad}")
    return out.dt.date


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.str.strip().replace({"-": None, "": None}), errors="coerce")


def parse_index_close(content: bytes) -> dict[str, dict]:
    """NIFTY 50 and India VIX rows of an ind_close_all file: {"nifty": {...}, "vix": {...}}."""
    df = read_csv_bytes(content)
    names = df["Index Name"].str.strip().str.lower()
    out = {}
    for key, wanted in [("nifty", NIFTY_NAMES), ("vix", VIX_NAMES)]:
        rows = df[names.isin(wanted)]
        if len(rows) == 1:
            r = rows.iloc[0]
            out[key] = {
                "date": pd.to_datetime(r["Index Date"].strip(), dayfirst=True).date(),
                "open": float(_num(pd.Series([r["Open Index Value"]]))[0]),
                "high": float(_num(pd.Series([r["High Index Value"]]))[0]),
                "low": float(_num(pd.Series([r["Low Index Value"]]))[0]),
                "close": float(_num(pd.Series([r["Closing Index Value"]]))[0]),
            }
    return out


def parse_fo_old(content: bytes) -> pd.DataFrame:
    """NIFTY index futures from an old-format F&O bhavcopy."""
    df = read_csv_bytes(content)
    df = df[(df["INSTRUMENT"].str.strip() == "FUTIDX") & (df["SYMBOL"].str.strip() == "NIFTY")]
    out = pd.DataFrame(
        {
            "date": parse_nse_dates(df["TIMESTAMP"]),
            "expiry": parse_nse_dates(df["EXPIRY_DT"]),
            "open": _num(df["OPEN"]),
            "high": _num(df["HIGH"]),
            "low": _num(df["LOW"]),
            "close": _num(df["CLOSE"]),
            "settle": _num(df["SETTLE_PR"]),
            "contracts": _num(df["CONTRACTS"]),
            "open_interest": _num(df["OPEN_INT"]),
            "underlying": float("nan"),
            "lot_size": float("nan"),
        }
    )
    return out[FUTURES_COLUMNS].sort_values("expiry").reset_index(drop=True)


def parse_fo_udiff(content: bytes) -> pd.DataFrame:
    """NIFTY index futures from a UDiFF F&O bhavcopy (same columns as :func:`parse_fo_old`)."""
    df = read_csv_bytes(content)
    df = df[(df["FinInstrmTp"].str.strip() == "IDF") & (df["TckrSymb"].str.strip() == "NIFTY")]
    out = pd.DataFrame(
        {
            "date": pd.to_datetime(df["TradDt"].str.strip()).dt.date,
            "expiry": pd.to_datetime(df["XpryDt"].str.strip()).dt.date,
            "open": _num(df["OpnPric"]),
            "high": _num(df["HghPric"]),
            "low": _num(df["LwPric"]),
            "close": _num(df["ClsPric"]),
            "settle": _num(df["SttlmPric"]),
            "contracts": _num(df["TtlTradgVol"]),
            "open_interest": _num(df["OpnIntrst"]),
            "underlying": _num(df["UndrlygPric"]),
            "lot_size": _num(df["NewBrdLotQty"]),
        }
    )
    return out[FUTURES_COLUMNS].sort_values("expiry").reset_index(drop=True)


def parse_yahoo_csv(path) -> pd.Series:
    """Close series from a yfinance CSV (3 header rows: Price / Ticker / Date)."""
    df = pd.read_csv(path, header=[0, 1], index_col=0)
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()]
    close = df.xs("Close", axis=1, level=0).iloc[:, 0].astype(float)
    close.index = close.index.date
    return close.dropna()
