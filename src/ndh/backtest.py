"""Phase 10: hedge real NIFTY months with the trained networks and with the benchmarks.

The paper tests its hedgers on simulated paths only. Here every hedger is run, unchanged, on
each non-overlapping 21-trading-day window of real NIFTY closes (2010-2026, about 195 windows):

* the option is the paper's (European call, K = 1; lookback call, K = 1.03), written at the
  window's first close, which is set to 1 (normalised units, decision 4);
* the hedger sees only what it would have known: the window's prices up to each day, and
  sigma = realised volatility of the 63 trading days before the window (Phase 9);
* the networks are the ones trained for the tax period the window starts in
  (configs/nifty_backtest.yaml: cost index k + 1 = period k); each window pays its own cost
  rate c (taxes of that day + half spread at that day's level);
* final wealth P is Eq. (4) on the real path: -Z + hedge gains - transaction costs.

Two hedge prices are used:

* "spot" (main case, decision 8): the hedge is traded at the index close, as in the paper;
* "futures" (robustness): the hedge is traded in NIFTY futures at their close, holding the
  nearest contract that expires after today and rolling into the next one when it expires.
  A roll pays the cost twice (sell the old contract, buy the new). The basis between futures
  and spot, which the paper's market does not have, is then part of the result.

Robustness variants (scripts/backtest_nifty.py runs all four):

* "main": as above, with the base half spread (half a tick);
* "stress_spread": every cost with the stress half spread (0.5 index points), using the
  networks trained for those costs;
* "vix_sigma": sigma = India VIX at the window's start (forward-looking) instead of the
  realised volatility (backward-looking), for every hedger including the networks' input;
* "overlapping": a window starting on every 5th trading day instead of every 21st, about four
  times as many (overlapping, so correlated) windows; intervals use a block bootstrap.

Risk is measured across windows. One real path per window means each number below rests on
about 195 outcomes, so every comparison carries a bootstrap confidence interval. Comparisons
between hedgers are paired (the same windows), which is also why the drift of the real market
does not need the term pi(0) of Eq. (7): it is the same for every hedger and cancels in the
differences.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp

from ndh.calibrate import cost_rate
from ndh.data.windows import build_windows
from ndh.experiment import make_hedger
from ndh.hedgers import WhalleyWilmottHedger
from ndh.market import TimeGrid
from ndh.options import OptionSpec

NETWORKS = ["band", "feedforward"]
BENCHMARKS = ["whalley_wilmott", "delta", "no_hedge"]
METHODS = NETWORKS + BENCHMARKS
COVID = (date(2020, 2, 1), date(2020, 6, 30))  # window starts in this range are "COVID"


# --------------------------------------------------------------------------- the windows


@dataclass
class RealWindows:
    """The backtest windows: one row of ``table`` and one row of ``prices`` per window."""

    table: pd.DataFrame  # start, end, level, sigma, vix, lot_size, c, period, cost_index
    prices: torch.Tensor  # (n_windows, length + 1) normalised closes, first column = 1
    dates: list[list[date]]  # the trading days of each window

    @property
    def sigma(self) -> torch.Tensor:
        return torch.tensor(self.table["sigma"].to_numpy(), dtype=self.prices.dtype)

    @property
    def cost(self) -> torch.Tensor:
        return torch.tensor(self.table["c"].to_numpy(), dtype=self.prices.dtype)


def period_of(day: date, periods: list[dict]) -> int:
    """Index of the tax period that contains ``day`` (the last one that started on or before)."""
    starts = [date.fromisoformat(str(p["from"])) for p in periods]
    k = bisect_right(starts, day) - 1
    if k < 0:
        raise ValueError(f"{day} is before the first cost period ({starts[0]})")
    return k


def make_windows(
    daily: pd.DataFrame,
    rules: dict,
    periods: list[dict],
    length: int = 21,
    lookback: int = 63,
    step: int | None = None,
    sigma_source: str = "realised",
    spread_case: str = "base",
) -> RealWindows:
    """Cut ``daily`` (columns date, nifty, vix) into windows, each with its sigma and its c.

    step: days between window starts (default ``length``: non-overlapping).
    sigma_source: "realised" (63 days before the window) or "vix" (India VIX at the start;
        windows without a VIX value keep the realised one, counted in ``sigma_from``).
    spread_case: "base" or "stress" half spread (ndh.spread), which also selects the networks
        (``cost_index``: ``index`` or ``index_stress`` of the window's period).
    """
    wins = build_windows(daily, length=length, step=step or length, lookback=lookback, rules=rules)
    key = "index" if spread_case == "base" else "index_stress"
    rows = []
    for w in wins:
        k = period_of(w["start"], periods)
        use_vix = sigma_source == "vix" and np.isfinite(w["vix"])
        if sigma_source not in {"realised", "vix"}:
            raise ValueError(f"unknown sigma source: {sigma_source!r}")
        rows.append(
            {
                "start": w["start"],
                "end": w["end"],
                "level": w["level"],
                "sigma": w["vix"] if use_vix else w["sigma"],
                "sigma_from": "vix" if use_vix else "realised",
                "realised_sigma": w["sigma"],
                "vix": w["vix"],
                "lot_size": w["lot_size"],
                "c": cost_rate(w["start"], w["level"], rules, spread_case=spread_case)["c"],
                "period": k,
                "cost_index": int(periods[k].get(key, k + 1)),
            }
        )
    prices = torch.tensor(np.array([w["prices"] for w in wins]), dtype=torch.float32)
    return RealWindows(pd.DataFrame(rows), prices, [w["dates"] for w in wins])


# --------------------------------------------------------------------------- the hedges


def model_path(models: Path, method: str, option: str, cost_index: int, seed: int, lr=1e-3) -> Path:
    """The weights trained at ``cost_index`` of nifty_backtest.yaml's cost list."""
    return Path(models) / f"{method}_{option}_c{cost_index:02d}_s{seed}_lr{lr:g}.pt"


@torch.no_grad()
def hedge_windows(
    method: str,
    option: OptionSpec,
    windows: RealWindows,
    grid: TimeGrid,
    cfg: dict,
    models: Path | None = None,
    seed: int = 0,
) -> torch.Tensor:
    """Holdings ``(n_windows, n_steps)`` chosen by ``method`` on every window."""
    prices, sigma = windows.prices, windows.sigma
    if method == "no_hedge":
        return torch.zeros_like(prices[:, :-1])
    if method == "delta":
        return option.delta(prices, grid, sigma)
    if method == "whalley_wilmott":  # each window's own cost rate sets its band width
        ww = WhalleyWilmottHedger(option, windows.cost.unsqueeze(1), cfg["risk"]["lam"])
        return ww(prices, grid, sigma)
    if method not in NETWORKS:
        raise ValueError(f"unknown method: {method!r}")
    hedge = torch.empty_like(prices[:, :-1])
    index = torch.tensor(windows.table["cost_index"].to_numpy())
    for k in sorted(set(index.tolist())):
        path = model_path(models, method, option.kind, k, seed)
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: train it with configs/nifty_backtest.yaml")
        net = make_hedger(method, option, cfg, 0.0)
        net.load_state_dict(torch.load(path, map_location="cpu"))
        net.eval()
        rows = index == k
        hedge[rows] = net(prices[rows], grid, sigma[rows])
    return hedge


# --------------------------------------------------------------------------- final wealth


def wealth_spot(
    option: OptionSpec, prices: torch.Tensor, hedge: torch.Tensor, cost: torch.Tensor
) -> dict[str, np.ndarray]:
    """Eq. (4) on real spot paths, with one cost rate per window.

    Returns P (final wealth), cost (transaction costs paid) and turnover (sum of |trades|).
    """
    previous = torch.cat([torch.zeros_like(hedge[:, :1]), hedge[:, :-1]], dim=1)
    trades = (hedge - previous).abs()
    paid = cost * (prices[:, :-1] * trades).sum(dim=1)
    gains = (hedge * torch.diff(prices, dim=1)).sum(dim=1)
    wealth = -option.payoff(prices) + gains - paid
    return {"P": wealth.numpy(), "cost": paid.numpy(), "turnover": trades.sum(dim=1).numpy()}


@dataclass
class FuturesLegs:
    """Futures prices met by a hedge held over one window (all divided by the spot level)."""

    now: np.ndarray  # price at t_i of the contract held over [t_i, t_i+1]
    next: np.ndarray  # price at t_i+1 of that same contract
    old: np.ndarray  # on a roll day, the price at t_i of the contract being closed; else nan
    rolled: np.ndarray  # True where the held contract changes at t_i


class FuturesBook:
    """All futures closes, indexed once: (day, expiry) -> close, and day -> expiries."""

    def __init__(self, futures: pd.DataFrame) -> None:
        cols = futures[["date", "expiry", "close"]].itertuples(index=False)
        self.close = {(d, e): c for d, e, c in cols}
        self.expiries_on: dict[date, list[date]] = {}
        for d, e in self.close:
            self.expiries_on.setdefault(d, []).append(e)
        for d in self.expiries_on:
            self.expiries_on[d].sort()


def futures_legs(futures, dates: list[date], level: float) -> FuturesLegs | None:
    """The contracts a futures hedge holds over ``dates``; None if a needed close is missing.

    ``futures`` is a FuturesBook (or a table, indexed on the fly). Rule: on each day hold the
    contract with the nearest expiry strictly after that day, so a contract is never carried
    into its expiry close; it is rolled on its expiry day.
    """
    book = futures if isinstance(futures, FuturesBook) else FuturesBook(futures)
    close, expiries_on = book.close, book.expiries_on
    n = len(dates) - 1
    now, nxt, old = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    rolled = np.zeros(n, dtype=bool)
    held_before = None
    for i in range(n):
        d = dates[i]
        later = [e for e in expiries_on.get(d, []) if e > d]
        if not later:
            return None
        held = later[0]
        now[i] = close.get((d, held), np.nan)
        nxt[i] = close.get((dates[i + 1], held), np.nan)
        if held_before is not None and held != held_before:
            rolled[i] = True
            old[i] = close.get((d, held_before), np.nan)
        held_before = held
    if np.isnan(now).any() or np.isnan(nxt).any() or np.isnan(old[rolled]).any():
        return None
    return FuturesLegs(now / level, nxt / level, old / level, rolled)


def wealth_futures(
    option: OptionSpec,
    prices: torch.Tensor,
    hedge: torch.Tensor,
    cost: torch.Tensor,
    legs: list[FuturesLegs | None],
) -> dict[str, np.ndarray]:
    """Eq. (4) with the hedge traded in futures; nan for windows without complete futures data.

    The option still pays on the spot index. Costs: c * price * |trade| on each trade; on a roll
    the whole old position is sold and the new one bought, each paying c.
    """
    h = hedge.numpy().astype(float)
    c = cost.numpy().astype(float)
    payoff = option.payoff(prices).numpy().astype(float)
    n = len(h)
    out = {k: np.full(n, np.nan) for k in ["P", "cost", "turnover"]}
    for w in range(n):
        leg = legs[w]
        if leg is None:
            continue
        previous = np.concatenate([[0.0], h[w, :-1]])
        trades = np.abs(h[w] - previous)
        paid = c[w] * np.where(
            leg.rolled,
            np.abs(previous) * np.nan_to_num(leg.old) + np.abs(h[w]) * leg.now,
            trades * leg.now,
        )
        turnover = np.where(leg.rolled, np.abs(previous) + np.abs(h[w]), trades)
        gains = (h[w] * (leg.next - leg.now)).sum()
        out["P"][w] = -payoff[w] + gains - paid.sum()
        out["cost"][w] = paid.sum()
        out["turnover"][w] = turnover.sum()
    return out


# --------------------------------------------------------------------------- measuring risk


def entropic(wealth, lam: float = 1.0, axis: int = -1):
    """rho(P) = (1 / lambda) log mean exp(-lambda P), the paper's price measure (Example 2.6)."""
    x = np.asarray(wealth, dtype=float)
    return (logsumexp(-lam * x, axis=axis) - np.log(x.shape[axis])) / lam


def summarize(wealth: np.ndarray, cost: np.ndarray, lam: float = 1.0) -> dict[str, float]:
    """Risk and cost of one hedger across the windows (nan windows are left out)."""
    ok = ~np.isnan(wealth)
    p, k = wealth[ok], cost[ok]
    worst = np.sort(p)[: max(1, int(np.ceil(0.05 * len(p))))]
    return {
        "windows": int(ok.sum()),
        "entropic": float(entropic(p, lam)),
        "mean": float(p.mean()),
        "std": float(p.std(ddof=1)) if len(p) > 1 else 0.0,
        "es95": float(-worst.mean()),  # average loss in the worst 5% of windows
        "mean_cost": float(k.mean()),
    }


def bootstrap_difference(
    a: list[np.ndarray],
    b: list[np.ndarray],
    lam: float = 1.0,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
    block: int = 1,
) -> dict[str, float]:
    """Paired bootstrap of rho(P_a) - rho(P_b) over windows (negative: a is less risky).

    ``a`` and ``b`` are lists over training seeds of per-window wealth; each statistic is the
    seed average, so the interval reflects which windows history happened to deliver, for the
    networks actually trained. Windows that are nan for either hedger are left out.
    ``block`` > 1 resamples runs of consecutive windows (moving-block bootstrap), for
    overlapping windows whose outcomes are correlated with their neighbours'.
    """
    a, b = np.vstack(a), np.vstack(b)
    ok = ~(np.isnan(a).any(0) | np.isnan(b).any(0))
    a, b = a[:, ok], b[:, ok]
    n = a.shape[1]
    point = float(entropic(a, lam).mean() - entropic(b, lam).mean())
    rng = np.random.default_rng(seed)
    if block <= 1:
        idx = rng.integers(0, n, size=(n_boot, n))
    else:
        n_blocks = -(-n // block)
        starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
        idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    diffs = entropic(a[:, idx], lam).mean(0) - entropic(b[:, idx], lam).mean(0)
    lo, hi = np.quantile(diffs, [(1 - level) / 2, (1 + level) / 2])
    return {"difference": point, "low": float(lo), "high": float(hi), "windows": int(n)}


def groups(table: pd.DataFrame, periods: list[dict]) -> dict[str, np.ndarray]:
    """Boolean masks over windows for the breakdowns: tax period, sigma third, COVID."""
    out: dict[str, np.ndarray] = {"all windows": np.ones(len(table), dtype=bool)}
    for k, p in enumerate(periods):
        out[f"period {k + 1}: {p['from']} to {p['to']}"] = (table["period"] == k).to_numpy()
    # rank first, so equal values (e.g. a flat VIX) still split into three groups
    third = pd.qcut(table["sigma"].rank(method="first"), 3, labels=["low", "middle", "high"])
    for name in ["low", "middle", "high"]:
        out[f"sigma {name} third"] = (third == name).to_numpy()
    start = pd.to_datetime(table["start"]).dt.date
    covid = ((start >= COVID[0]) & (start <= COVID[1])).to_numpy()
    out["COVID (starts Feb-Jun 2020)"] = covid
    out["outside COVID"] = ~covid
    return out
