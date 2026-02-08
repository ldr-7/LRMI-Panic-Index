# US Panic Index Dashboard

A Python-based composite market stress indicator displayed with a Bloomberg Terminal aesthetic.

## Overview

The **US Panic Index** is a composite indicator (scaled 0–10) built from four market stress components:

| Component | Ticker | What It Measures |
|---|---|---|
| Equity Volatility | `^VIX` | Implied volatility of S&P 500 options |
| Treasury Volatility | `TLT` (derived) | Rolling 20-day std-dev of TLT returns (MOVE proxy) |
| Credit Stress | `HYG` (inverted) | High-yield corporate bond spreads proxy |
| Equity Tail Risk | `^SKEW` | CBOE SKEW — tail risk in S&P 500 options |

## Methodology

1. **Fetch** ~2 years of daily data for each component via `yfinance`.
2. **Compute** 252-day rolling Z-scores for each series (clipped to ±3).
3. **Average** the Z-scores into a Composite Stress Score.
4. **Scale** the composite to a 0–10 range (where 10 = max historical stress).

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python us_panic_index.py
```

This generates `us_panic_index.png` — a Bloomberg-terminal-style chart covering Feb 2025 to Feb 2026.

## Output

The chart includes:
- **White line**: US Panic Index (0–10 scale)
- **Red horizontal line**: Stress threshold at 9.2
- **Footer**: Summary statistics (High, Low, Avg., Last, StdDev)
- **Bloomberg aesthetic**: Black background, monospace date labels, right-side Y-axis

## Requirements

- Python 3.10+
- `yfinance`, `matplotlib`, `pandas`, `numpy`
