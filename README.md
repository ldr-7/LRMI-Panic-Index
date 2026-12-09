# US Panic Index Dashboard

A Python-based composite market stress indicator displayed with a Bloomberg Terminal aesthetic.

## Overview

The **US Panic Index** is the expanding historical percentile (0–100) of a composite built from four market stress components:

| Component | Source | What It Measures |
|---|---|---|
| Equity Volatility | Cboe official VIX history | Implied volatility of S&P 500 options |
| Treasury Volatility | `TLT` (derived, dividend-adjusted) | 20-session realized vol of TLT returns (MOVE proxy) |
| Credit Stress | `HYG` (inverted, dividend-adjusted) | High-yield corporate bond price proxy |
| Equity Tail Risk | Cboe official SKEW history | Tail risk priced in S&P 500 options |

## Methodology

The frozen specification lives in `panic_core.py`.

1. **Calendar**: every input is aligned to NYSE sessions. Prints on non-session days (e.g. Cboe holiday VIX values) are dropped.
2. **Z-scores**: 252-session rolling z-score per component (minimum 60 observations), clipped to ±3.
3. **Composite**: equal-weight mean of the four z-scores, computed only when all four exist. A session with any missing input is flagged and left blank; it is never averaged from a partial set.
4. **Bond vol gaps**: TLT realized vol needs 18 of the last 20 daily returns, so one missing TLT close does not blank it for 20 sessions. Longer gaps blank it and raise a warning.
5. **Index**: each day's composite is ranked against all prior valid days (minimum 252), using only data available that day.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python us_panic_index.py                 # trailing 365 days ending today
python us_panic_index.py --end 2026-12-08 --days 730
```

Data warnings (dropped off-session prints, sessions with missing inputs, blank bond vol) are printed during the run.

## Output

The chart includes:
- **White line**: US Panic Index (percentile, 0–100)
- **Red horizontal line**: 90th percentile
- **Dotted vertical lines**: sessions with a missing input
- **Footer**: High, Low, Avg., Last percentile and the latest raw composite

## Tests

```bash
python -m pytest
```

Covers holiday prints, missing inputs, bond-vol gaps, look-ahead (truncation invariance) and adjusted-price fetching.

## Research

`research/` holds the frozen data snapshot, the Phase 1 audit, the Phase 2 test specification, and the Phase 2 results.

**Phase 2 verdict (2026-12-09, `research/PHASE2_RESULTS.md`):** out of sample (2013–2026), the index adds no forecasting value over VIX plus trailing realized vol. Show it as market context only; it is not used for risk decisions for IWM. The only clean test going forward is the append-only forward log (`research/forward_log.csv`).

## Requirements

- Python 3.10+
- `yfinance`, `matplotlib`, `pandas`, `numpy`, `pandas_market_calendars`, `requests`, `pytest`
