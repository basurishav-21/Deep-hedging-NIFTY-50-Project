# Phase 1: The NIFTY data pipeline

**What this phase does:** gathers nearly 17 years (Jan 2010 to Nov 2026) of real NIFTY 50 data, checks it against independent
sources, and cuts it into one-month windows for the backtest. The paper itself uses no real data;
this phase supplies the NIFTY inputs for Phases 9–10.
Code: `src/ndh/data/`, `scripts/probe_sources.py`, `scripts/download_data.py`,
`scripts/build_data.py`, `configs/market_rules.yaml`. Tests: `tests/test_data.py`.

## 1. Sources (all free, checked from the laptop by `probe_sources.py`)

| Data | Source | Coverage | Used for |
| --- | --- | --- | --- |
| NIFTY 50 and India VIX daily close | NSE file `ind_close_all_DDMMYYYY.csv` | From a start date the downloader finds (present in 2018, absent in 2010) | Main source of closes |
| NIFTY 50 and India VIX daily close | Yahoo Finance `^NSEI`, `^INDIAVIX` | Dec 2009 – Nov 2026 | Closes before NSE's files start, plus an independent check |
| NIFTY index futures (every contract, every day) | NSE F&O daily file, **old format** | 2010 – 5 Jul 2024 | Trading calendar, futures for the Phase 10 robustness test |
| Same, **new UDiFF format** | NSE F&O daily file | 5 Jul 2024 – today | Same, plus NSE's own spot close and **lot size** |

**Findings from the probe (30 Nov 2026):**

- Every NSE file downloads directly, with no cookies or log-in. (Visiting nseindia.com's home page
  is blocked, but isn't needed.)
- My workspace can't reach NSE or Yahoo, so all downloads run on your laptop.
- **Both F&O formats exist on 5 Jul 2024**, which gives one day to check they agree. They do, exactly.
- NSE, Yahoo and NSE's own futures file give **the same NIFTY close** on every sample day,
  differing by under 0.000005%.

## 2. Handling the rule changes (`configs/market_rules.yaml`)

Every rule that changed during 2010–2026 is listed with the date it took effect and a source link:

| Rule | History |
| --- | --- |
| STT on selling futures | 0.017% → 0.01% (Jun 2013) → 0.0125% (Apr 2023) → 0.02% (Oct 2024) → 0.05% (Apr 2026) |
| NSE transaction charge on futures | ≈0.0019% → 0.00173% (Oct 2024) |
| NIFTY lot size | 50 → 25 (Oct 2014) → 75 (Aug 2015) → 50 (Jun 2021) → 25 (Apr 2024) → 75 (Jan 2025) → 65 (Dec 2025) |
| Monthly expiry day | Thursday → Tuesday (Sep 2025) |

SEBI fee, stamp duty and GST are smaller items marked "unverified". They're re-checked when the cost
rate c is calibrated in Phase 9. **The lot sizes are verified automatically** against NSE's own
files, which record the lot size on every row from July 2024. Any mismatch is listed in the data
report.

Why the rules matter, and why they don't break anything:

- **Lot size and index level** only affect rupee reporting. Results are computed in normalised
  units (S₀ = 1), so a window from 2012 and one from 2026 are directly comparable.
- **Taxes and charges** change the cost c. Each window gets the c in force on its start date.
- **Expiry day** doesn't affect the windows: they're a fixed 21 trading days, not tied to expiries.
- **File format change:** each format has its own parser, both produce identical columns, and the
  overlap day proves they agree.

## 3. Downloading (`scripts/download_data.py`)

```powershell
python scripts/download_data.py
```

- **Resumable:** stop it any time with Ctrl + C; the next run skips finished days.
- **Remembers holidays:** a "file not found" (weekend, holiday, or a format not yet published) is
  noted in `missing.txt`, so it isn't asked for again.
- **Polite:** a quarter-second pause between requests, and retries with longer pauses on errors.
  The full window is about 7,000 requests, so expect **roughly an hour**.
- **Small:** each F&O file (up to 1 MB) is cut down on arrival to the few NIFTY futures rows, so
  the full history takes a few MB.
- **Finds where NSE's index files begin** by searching month by month (a binary search, about 30
  requests instead of hundreds).

Everything goes into `data/raw/`, which Git ignores: NSE's terms limit redistribution, so we share
the scripts, not the data.

## 4. Cleaning and cross-checking (`scripts/build_data.py`)

```powershell
python scripts/build_data.py
```

| Rule | Why |
| --- | --- |
| **Trading calendar = days with an NSE F&O file or an NSE index-close file** | Both are the exchange's own records of when trading happened. NSE's archive misses a few F&O files (e.g. 30 Mar 2021, whose index file exists), so using either avoids dropping real trading days. On such days there is no futures price; none is invented. Days only Yahoo has (2013-10-09 and the Saturday budget session of 2025-02-01) are listed in the report and left out: one daily step is merged into the next, the prices on every kept day are unaffected. |
| **Days with no NIFTY close from any source are dropped from the windows** | 7 days in 2010-2012 (before NSE's index files start, Yahoo has gaps), e.g. 2010-11-05 (Diwali Muhurat session). The return across such a day is merged into the next step; 7 of 4,173 days. |
| **NIFTY close: NSE's index file first, Yahoo otherwise** | Official source first, independent backup for the early years |
| **Every source compared on every shared day** | NSE vs Yahoo, and NSE vs the spot price inside NSE's futures file. The report gives how many days agree within 0.01%, plus the largest gap and its date. |
| **Old vs new F&O format compared on 5 Jul 2024** | Proves the two parsers agree |
| **Every daily move above 5% is listed, never deleted** | A real crash (March 2020) and a data error both look like big moves. A human decides, not the code. |

The output is a data-quality report at **`results/data/data_report.md`**. It's committed, so
readers can see the checks.

## 5. The backtest windows (step 1.6)

The history is cut into **non-overlapping 21-trading-day windows**, roughly one month each and
about 195 in total. Each window has:

- **22 prices, normalised so the first is 1**: the same units as the paper's simulation;
- **σ from the past only**: realised volatility of the 63 trading days (about 3 months) up to and
  including the window's first day, annualised with √252. A test changes prices *after* the start
  and confirms σ doesn't move: no peeking at the future;
- **India VIX on the first day**, as an alternative σ for Phase 9;
- **the STT, exchange charge and lot size in force on the first day**.

**Assumption:** the 63-day look-back for σ is our choice; the paper has no real data. Phase 9
compares it with VIX.

## What the tests prove (33 tests)

- Every tax period and lot size is looked up correctly on dates either side of each change, and
  every rule has a source.
- Both F&O parsers keep only NIFTY index futures (not stock futures or options) and give identical
  results on the same contract. The index parser handles NIFTY's older names ("CNX Nifty").
- The downloader saves, records holidays, retries network errors and resumes without
  re-downloading. The start-date search uses fewer than 70 requests.
- The build chooses NSE over Yahoo, ignores Yahoo's holiday rows, counts the overlap day once,
  and checks lot sizes.
- Windows have the right length and normalisation, use only past data for σ, and carry the right
  rules.
