"""The two derivatives of the paper's experiments, bundled with what hedging needs from them.

* European call, K = 1 (Example 2.1, Section 5.1).
* Lookback call with fixed strike, K = 1.03 (Example 2.2, Section 5.2).

For each: the payoff, the network inputs I_t of Section 5, and the Black-Scholes delta and
gamma that the networks (Section 5) and the Whalley-Wilmott band (Eq. 20) build on.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ndh.greeks import (
    european_call_delta,
    european_call_gamma,
    lookback_call_delta_gamma,
)
from ndh.market import TimeGrid, european_call_payoff, lookback_call_payoff, per_path


@dataclass(frozen=True)
class OptionSpec:
    kind: str  # "european" | "lookback"
    strike: float
    # lookback greeks: "continuous" (the paper, pfhedge) or "daily" (BGK-corrected, Phase 8)
    monitoring: str = "continuous"

    def __post_init__(self) -> None:
        if self.kind not in {"european", "lookback"}:
            raise ValueError(f"unknown option kind: {self.kind!r}")
        if self.monitoring not in {"continuous", "daily"}:
            raise ValueError(f"unknown monitoring: {self.monitoring!r}")

    def _monitoring_dt(self, grid: TimeGrid) -> float | None:
        return grid.dt if self.monitoring == "daily" else None

    @classmethod
    def from_config(cls, cfg: dict) -> OptionSpec:
        return cls(kind=cfg["option"]["kind"], strike=float(cfg["option"]["strike"]))

    @property
    def n_features(self) -> int:
        """Size of I_t: 3 for the European option, 4 for the lookback (adds M_t)."""
        return 3 if self.kind == "european" else 4

    def payoff(self, prices: torch.Tensor) -> torch.Tensor:
        if self.kind == "european":
            return european_call_payoff(prices, self.strike)
        return lookback_call_payoff(prices, self.strike)

    def features(self, prices: torch.Tensor, grid: TimeGrid, sigma) -> torch.Tensor:
        """Network inputs I_t at every decision time t_0, ..., t_{n-1}.

        Section 5.1: I_t = {log(S_t / K), T - t, sigma}.
        Section 5.2 adds M_t = max over t_j <= t of log(S_{t_j} / K).

        Returns ``(n_paths, n_steps, n_features)``.
        """
        s = prices[:, :-1]
        log_moneyness = torch.log(s / self.strike)
        tau = grid.time_to_maturity[:-1].to(prices).expand_as(s)
        vol = per_path(sigma, s) * torch.ones_like(s)  # one sigma, or one per path
        columns = [log_moneyness, tau, vol]
        if self.kind == "lookback":
            columns.append(torch.cummax(log_moneyness, dim=1).values)
        return torch.stack(columns, dim=-1)

    def _running_max(self, prices: torch.Tensor) -> torch.Tensor:
        return torch.cummax(prices, dim=1).values[:, :-1]

    def delta(self, prices: torch.Tensor, grid: TimeGrid, sigma) -> torch.Tensor:
        """Black-Scholes delta at every decision time, ``(n_paths, n_steps)``."""
        s = prices[:, :-1]
        tau = grid.time_to_maturity[:-1].to(prices)
        sigma = per_path(sigma, s)
        if self.kind == "european":
            return european_call_delta(s, tau, sigma, self.strike)
        delta, _ = lookback_call_delta_gamma(
            s, self._running_max(prices), tau, sigma, self.strike, self._monitoring_dt(grid)
        )
        return delta

    def gamma(self, prices: torch.Tensor, grid: TimeGrid, sigma) -> torch.Tensor:
        """Black-Scholes gamma at every decision time, ``(n_paths, n_steps)``."""
        s = prices[:, :-1]
        tau = grid.time_to_maturity[:-1].to(prices)
        sigma = per_path(sigma, s)
        if self.kind == "european":
            return european_call_gamma(s, tau, sigma, self.strike)
        _, gamma = lookback_call_delta_gamma(
            s, self._running_max(prices), tau, sigma, self.strike, self._monitoring_dt(grid)
        )
        return gamma
