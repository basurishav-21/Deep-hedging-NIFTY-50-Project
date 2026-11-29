# NIFTY 50 Deep Hedging: No-Transaction Band Network

A from-scratch reproduction of **Imaki, Imajo, Ito, Minami & Nakagawa (2021), _No-Transaction Band
Network: A Neural Network Architecture for Efficient Deep Hedging_ ([arXiv:2103.01775](https://arxiv.org/abs/2103.01775))**,
followed by the same method calibrated to, and backtested on, the NIFTY 50 index.

> **Status:** Phases 0-9 built; Phase 8 (replication) and Phase 9 (NIFTY simulation) run on Kaggle.
> This README grows with each phase; the final version will explain the results for readers new to the maths.

## What this project does

1. **Replicates the paper** on its own simulated market: every formula is implemented as its own
   tested function, in the paper's order, citing its equation number.
2. **Builds on it with NIFTY 50**: the same method, with volatility and trading costs measured from
   real NIFTY data, then backtested on real NIFTY price paths from 2010 to 2026.

The method is not changed. Where the paper leaves a detail unstated, the choice is written down in
[`docs/`](docs/) as an explicit assumption.

## Project layout

```text
configs/   experiment settings (base.yaml = the paper's Section 5)
src/ndh/   the package: one module per paper section
scripts/   command-line entry points
tests/     automated checks (pytest)
docs/      plain-language explanation of every step
results/   tables and figures produced by the experiments
```

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest
```

On Linux or macOS, activate with `source .venv/bin/activate` instead.

## Reference

Imaki, S., Imajo, K., Ito, K., Minami, K. and Nakagawa, K. (2021). No-Transaction Band Network:
A Neural Network Architecture for Efficient Deep Hedging. arXiv:2103.01775.

## Licence

MIT, see [LICENSE](LICENSE).
