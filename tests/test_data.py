"""Phase 1 tests: rules lookup, NSE parsers, downloader logic, build checks and windows.

All files here are small synthetic stand-ins written in NSE's exact formats (headers copied
from real files), so the tests never touch the network and no NSE data is committed.
"""

import datetime as dt
import io
import math
import zipfile

import numpy as np
import pandas as pd
import pytest

from ndh.data.build import build, front_month
from ndh.data.parsers import parse_fo_old, parse_fo_udiff, parse_index_close
from ndh.data.rules import load_rules, rule_on
from ndh.data.sources import (
    DailyStore,
    download_daily,
    find_first_available,
    fo_old_url,
    fo_udiff_url,
    index_close_url,
)
from ndh.data.windows import build_windows, realised_vol

D = dt.date

OLD_HEADER = (
    "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,"
    "CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,"
)
UDIFF_HEADER = (
    "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,"
    "FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,"
    "PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,"
    "TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4"
)
INDEX_HEADER = (
    "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
    "Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield"
)


def zipped(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, text)
    return buf.getvalue()


def old_file(day: str, rows: list[tuple]) -> bytes:
    """rows: (expiry 'DD-Mon-YYYY', close, open_interest); plus a stock future and an option."""
    lines = [OLD_HEADER]
    for exp, close, oi in rows:
        lines.append(
            f"FUTIDX,NIFTY,{exp},0,XX,{close},{close},{close},{close},{close},100,1,{oi},0,{day},"
        )
    lines.append(f"FUTSTK,INFY,{rows[0][0]},0,XX,1,1,1,1,1,1,1,1,0,{day},")
    lines.append(f"OPTIDX,NIFTY,{rows[0][0]},5000,CE,9,9,9,9,9,1,1,1,0,{day},")
    return zipped("fo.csv", "\n".join(lines) + "\n")


def udiff_file(day: str, rows: list[tuple], spot: float, lot: int) -> bytes:
    """rows: (expiry 'YYYY-MM-DD', close, open_interest)."""
    lines = [UDIFF_HEADER]
    for exp, close, oi in rows:
        lines.append(
            f"{day},{day},FO,NSE,IDF,1,,NIFTY,,{exp},{exp},,,NIFTY FUT,{close},{close},{close},"
            f"{close},{close},{close},{spot},{close},{oi},0,100,1,1,F1,{lot},,,,,"
        )
    lines.append(
        f"{day},{day},FO,NSE,STF,2,,INFY,,{rows[0][0]},{rows[0][0]},,,X,1,1,1,1,1,1,1,1,1,0,1,1,1,F1,400,,,,,"
    )
    return zipped("bhav.csv", "\n".join(lines) + "\n")


def index_file(day: str, nifty: float, vix: float, nifty_name: str = "Nifty 50") -> bytes:
    return (
        f"{INDEX_HEADER}\nNifty Bank,{day},1,1,1,1,0,0,1,1,1,1,1\n"
        f"{nifty_name},{day},{nifty},{nifty},{nifty},{nifty},0,0,1,1,1,1,1\n"
        f"India VIX,{day},{vix},{vix},{vix},{vix},0,0,-,-,-,-,-\n"
    ).encode()


# ---------------------------------------------------------------- rules (step 1.4)


@pytest.mark.parametrize(
    "day,stt",
    [
        (D(2013, 5, 31), 0.017),
        (D(2013, 6, 1), 0.010),
        (D(2023, 4, 1), 0.0125),
        (D(2024, 9, 30), 0.0125),
        (D(2024, 10, 1), 0.020),
        (D(2026, 4, 1), 0.050),
    ],
)
def test_stt_periods(day, stt):
    assert rule_on(load_rules(), "stt_futures_sell", day) == stt


@pytest.mark.parametrize(
    "day,lot",
    [
        (D(2012, 1, 2), 50),
        (D(2015, 1, 5), 25),
        (D(2018, 6, 1), 75),
        (D(2022, 1, 3), 50),
        (D(2024, 7, 5), 25),
        (D(2025, 6, 2), 75),
        (D(2026, 11, 27), 65),
    ],
)
def test_lot_sizes(day, lot):
    assert rule_on(load_rules(), "nifty_lot_size", day) == lot


def test_expiry_weekday_change():
    rules = load_rules()
    assert rule_on(rules, "expiry_weekday", D(2025, 8, 29)) == "Thursday"
    assert rule_on(rules, "expiry_weekday", D(2025, 9, 1)) == "Tuesday"


def test_every_rule_has_a_source():
    for name, periods in load_rules().items():
        assert all(p.get("source") for p in periods), name


def test_rule_before_first_period_raises():
    with pytest.raises(ValueError):
        rule_on(load_rules(), "nifty_lot_size", D(2001, 1, 1))


# ---------------------------------------------------------------- parsers


def test_parse_old_format_keeps_only_nifty_index_futures():
    df = parse_fo_old(
        old_file(
            "04-JAN-2010", [("25-Feb-2010", 5247.8, 520750), ("28-Jan-2010", 5239.8, 23014150)]
        )
    )
    assert len(df) == 2
    assert list(df["expiry"]) == [D(2010, 1, 28), D(2010, 2, 25)]  # sorted by expiry
    assert df.loc[0, "close"] == 5239.8 and df.loc[0, "open_interest"] == 23014150
    assert df["date"].unique().tolist() == [D(2010, 1, 4)]
    assert df["lot_size"].isna().all()  # the old format has no lot size


def test_parse_udiff_matches_old_columns_and_reads_spot_and_lot():
    new = parse_fo_udiff(
        udiff_file("2024-07-05", [("2024-07-25", 24379.4, 14171325)], 24323.85, 25)
    )
    old = parse_fo_old(old_file("05-JUL-2024", [("25-Jul-2024", 24379.4, 14171325)]))
    assert list(new.columns) == list(old.columns)
    assert new.loc[0, "underlying"] == 24323.85 and new.loc[0, "lot_size"] == 25
    cols = ["date", "expiry", "close", "settle", "open_interest"]
    pd.testing.assert_frame_equal(new[cols], old[cols])


def test_parse_old_format_two_digit_years():
    """Real NSE quirk: some 2012 files write dates as 14-May-12 instead of 14-MAY-2012."""
    df = parse_fo_old(old_file("14-May-12", [("31-May-12", 4950.0, 1), ("28-Jun-12", 4960.0, 2)]))
    assert df["date"].unique().tolist() == [D(2012, 5, 14)]
    assert list(df["expiry"]) == [D(2012, 5, 31), D(2012, 6, 28)]


def test_unknown_date_format_is_an_error():
    with pytest.raises(ValueError):
        parse_fo_old(old_file("May 14 2012", [("31-May-12", 4950.0, 1)]))


def test_unparseable_file_is_kept_and_download_continues(tmp_path):
    def fake_fetch(url):
        if "14MAY2012" in url:
            return 200, b"PK this is not a zip"
        return 200, old_file("15-MAY-2012", [("31-May-2012", 4950.0, 1)])

    store = DailyStore(tmp_path)
    counts = download_daily("fo_old", [D(2012, 5, 14), D(2012, 5, 15)], store, fake_fetch)
    assert counts["saved"] == 1 and counts["parse_errors"] == 1
    assert (tmp_path / "unparsed" / "2012-05-14.raw").exists()
    assert "2012-05-14" in (tmp_path / "unparsed" / "errors.txt").read_text()
    assert not store.known(D(2012, 5, 14))  # retried on the next run, after a fix


@pytest.mark.parametrize("name", ["Nifty 50", "CNX Nifty", "S&P CNX Nifty"])
def test_parse_index_close_handles_old_index_names(name):
    out = parse_index_close(index_file("01-06-2018", 10696.2, 13.57, name))
    assert out["nifty"]["close"] == 10696.2 and out["nifty"]["date"] == D(2018, 6, 1)
    assert out["vix"]["close"] == 13.57


# ---------------------------------------------------------------- downloader logic


def test_url_patterns():
    assert index_close_url(D(2026, 11, 27)).endswith("/content/indices/ind_close_all_27112026.csv")
    assert fo_old_url(D(2010, 1, 4)).endswith("/DERIVATIVES/2010/JAN/fo04JAN2010bhav.csv.zip")
    assert fo_udiff_url(D(2024, 7, 8)).endswith(
        "/content/fo/BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip"
    )


def test_download_saves_marks_missing_and_resumes(tmp_path):
    calls = []

    def fake_fetch(url):
        calls.append(url)
        if "05JAN2010" in url:
            return 404, b""  # a holiday
        if "06JAN2010" in url:
            return -1, b""  # a network error
        return 200, old_file("04-JAN-2010", [("28-Jan-2010", 5239.8, 1)])

    days = [D(2010, 1, 4), D(2010, 1, 5), D(2010, 1, 6)]
    counts = download_daily("fo_old", days, DailyStore(tmp_path), fake_fetch)
    assert counts == {"saved": 1, "missing": 1, "skipped": 0, "errors": 1, "parse_errors": 0}
    assert (tmp_path / "2010-01-04.csv").exists()
    assert (tmp_path / "missing.txt").read_text().split() == ["2010-01-05"]
    calls.clear()
    counts = download_daily("fo_old", days, DailyStore(tmp_path), fake_fetch)
    assert counts["skipped"] == 2 and len(calls) == 1  # only the failed day is retried


def test_find_first_available_by_binary_search():
    first_day = D(2016, 3, 9)
    calls = []

    def fake_fetch(url):
        calls.append(url)
        day = dt.datetime.strptime(url[-12:-4], "%d%m%Y").date()
        return (200, b"x") if day >= first_day else (404, b"")

    found = find_first_available(index_close_url, fake_fetch, D(2010, 1, 1), D(2026, 11, 27))
    assert found == D(2016, 3, 1)
    assert len(calls) < 70  # a binary search, not 200 months x 7 days


# ---------------------------------------------------------------- build (step 1.5)


def test_build_uses_nse_first_checks_overlap_and_lot_sizes(tmp_path):
    raw = tmp_path / "raw"
    for k in ["fo_old", "fo_udiff", "index_close", "yahoo"]:
        (raw / k).mkdir(parents=True)
    parse_fo_old(old_file("04-JUL-2024", [("25-Jul-2024", 24300.0, 5)])).to_csv(
        raw / "fo_old" / "2024-07-04.csv", index=False
    )
    parse_fo_old(old_file("05-JUL-2024", [("25-Jul-2024", 24379.4, 9)])).to_csv(
        raw / "fo_old" / "2024-07-05.csv", index=False
    )
    parse_fo_udiff(udiff_file("2024-07-05", [("2024-07-25", 24379.4, 9)], 24323.85, 25)).to_csv(
        raw / "fo_udiff" / "2024-07-05.csv", index=False
    )
    (raw / "index_close" / "2024-07-05.csv").write_bytes(index_file("05-07-2024", 24323.85, 12.7))
    # 8 Jul: NSE's archive has the index file but not the F&O file; still a trading day
    (raw / "index_close" / "2024-07-08.csv").write_bytes(index_file("08-07-2024", 24320.55, 13.0))
    yahoo = (
        "Price,Adj Close,Close\nTicker,^NSEI,^NSEI\nDate,,\n"
        "2024-07-04,24302.15,24302.15\n2024-07-05,24323.85,24323.85\n2024-07-06,1,1\n"
    )
    (raw / "yahoo" / "nifty.csv").write_text(yahoo)
    (raw / "yahoo" / "vix.csv").write_text(yahoo.replace("^NSEI", "^INDIAVIX"))

    daily, futures, checks = build(raw, D(2024, 1, 1), D(2024, 12, 31))
    # calendar = days with an F&O file or an NSE index file
    assert list(daily["date"]) == [D(2024, 7, 4), D(2024, 7, 5), D(2024, 7, 8)]
    assert list(daily["nifty_source"]) == ["yahoo", "nse", "nse"]
    assert checks["days_without_fo_file"] == ["2024-07-08"]
    assert pd.isna(daily["front_future"].iloc[-1])  # no futures price is invented
    assert checks["old_vs_udiff_overlap"]["max_abs_difference"] == 0.0
    assert checks["nse_vs_yahoo_nifty"]["agree_within_0.01pct"] == 1
    assert checks["lot_size_days_checked"] == 1 and checks["lot_size_mismatches"] == []
    assert checks["yahoo_days_not_trading_days"] == ["2024-07-06"]  # Yahoo only: listed, not added
    assert len(futures) == 2  # the overlap day is counted once


def test_front_month_skips_expired_contracts():
    f = pd.DataFrame(
        {
            "date": [D(2024, 7, 26)] * 2,
            "expiry": [D(2024, 7, 25), D(2024, 8, 29)],
            "close": [1.0, 2.0],
        }
    )
    assert front_month(f)["expiry"].tolist() == [D(2024, 8, 29)]


# ---------------------------------------------------------------- windows (step 1.6)


def synthetic_daily(n=200, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2015-01-01", periods=n).date
    closes = 8000 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame({"date": days, "nifty": closes, "vix": 15.0})


def test_windows_shape_and_normalisation():
    w = build_windows(synthetic_daily(), length=21, step=21, lookback=63)
    assert len(w) == (200 - 21 - 63 - 1) // 21 + 1
    for win in w:
        assert len(win["prices"]) == 22 and win["prices"][0] == 1.0
        assert win["vix"] == pytest.approx(0.15)
    assert (w[1]["start"] - w[0]["start"]).days >= 21  # non-overlapping


def test_window_sigma_uses_only_the_past():
    daily = synthetic_daily()
    base = build_windows(daily, step=21)
    shocked = daily.copy()
    k = daily.index[daily["date"] == base[2]["start"]][0]
    shocked.loc[k + 1 :, "nifty"] *= np.exp(np.linspace(0, 0.5, len(shocked) - k - 1))
    after = build_windows(shocked, step=21)
    assert after[2]["sigma"] == base[2]["sigma"]  # future changes leave sigma alone
    assert not np.allclose(after[2]["prices"], base[2]["prices"])


def test_realised_vol_known_value():
    r = np.array([0.01, -0.01] * 40)
    assert realised_vol(r) == pytest.approx(np.std(r, ddof=1) * math.sqrt(252))
    assert realised_vol(r) == pytest.approx(0.01 * math.sqrt(252), rel=0.01)


def test_window_carries_the_rules_of_its_start_date():
    daily = synthetic_daily(400)
    daily["date"] = pd.bdate_range("2024-03-01", periods=400).date
    for win in build_windows(daily):
        rules = load_rules()
        assert win["lot_size"] == rule_on(rules, "nifty_lot_size", win["start"])
        assert win["stt_sell_pct"] == rule_on(rules, "stt_futures_sell", win["start"])
