# US Panic Index Dashboard

A Python-based composite market stress indicator (0–10) built from **8 cross-asset signals** and displayed with a Bloomberg Terminal aesthetic.

## Overview — Cross-Asset Risk Appetite Model

| # | Signal | Ticker(s) | Convention |
|---|--------|-----------|------------|
| 1 | Equity Volatility | `^VIX` | higher = panic |
| 2 | Treasury Volatility | `TLT` (20-day rolling vol) | higher = panic |
| 3 | Equity Tail Risk | `^SKEW` | higher = panic |
| 4 | HY Credit Stress | `HYG` (inverted) | lower price = panic |
| 5 | Credit Spreads | `LQD / IEF` ratio | lower = panic |
| 6 | Forex Risk-On/Off | `AUDJPY=X` | lower = panic |
| 7 | Equity Beta Appetite | `SPHB / SPLV` ratio | lower = panic |
| 8 | Growth Expectations | `HG=F / GC=F` (Copper/Gold) | lower = panic |

## Methodology

1. **Fetch** ~2 years of daily data for all 11 tickers via `yfinance`.
2. **Derive** 8 component series and compute **60-day rolling Z-scores**.
3. **Invert** Z-scores where "higher = more panic" so all signals share the same direction.
4. **Average** the 8 standardised signals into a Composite Stress Score.
5. **Smooth** with a **10-day EMA** to reduce daily noise.
6. **Soft-scale** to 0–10: Z=0 → 5.0 (neutral), Z=+2 → 9.0, Z=−2 → 1.0.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python us_panic_index.py
```

Generates `us_panic_index.png` — a Bloomberg-terminal-style chart (Feb 2025 – Feb 2026).

## Chart Features

- **White line**: US Panic Index (0–10 scale) with 10-day EMA smoothing
- **Red horizontal line**: Stress threshold at 9.2
- **Sentiment label** (top-left):
  - `EXTREME PANIC` (red) when score > 8.0
  - `EUPHORIA / GREED` (green) when score < 2.0
  - `NEUTRAL / STABLE` (white) otherwise
- **Footer**: High, Low, Avg., Last (with 1-day change), StdDev
- **Red alert**: "Last" value turns red when above 9.0

## Requirements

- Python 3.10+
- `yfinance`, `matplotlib`, `pandas`, `numpy`
