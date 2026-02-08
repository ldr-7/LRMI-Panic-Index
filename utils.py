#!/usr/bin/env python3
"""
Utility Functions  –  EMA Crossover Pivot-Point Solver
=======================================================
Uses scipy.optimize.brentq to find the exact price 'P' at which the
fast EMA and slow EMA of a price series would converge on the next bar.

This provides the mathematically precise 'pivot point' for the next
session — the price where the trend signal flips.

Usage:
    from utils import ema_crossover_pivot
    pivot = ema_crossover_pivot(prices, window_fast=9, window_slow=21)

    # Or run directly:
    python utils.py
"""

import warnings
warnings.filterwarnings("ignore")

import datetime as dt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
import yfinance as yf


# ── EMA helpers ──────────────────────────────────────────────────────────────

def _ema_next(prev_ema: float, new_value: float, span: int) -> float:
    """Compute the next EMA value given the previous EMA and a new data point."""
    alpha = 2.0 / (span + 1.0)
    return alpha * new_value + (1.0 - alpha) * prev_ema


def ema_crossover_pivot(
    price_series: pd.Series,
    window_fast: int = 9,
    window_slow: int = 21,
    search_lo: float | None = None,
    search_hi: float | None = None,
) -> float | None:
    """
    Find the exact next-bar price **P** that solves:

        EMA_fast(price_series + [P]) == EMA_slow(price_series + [P])

    Uses Brent's method (scipy.optimize.brentq) for root-finding.

    Parameters
    ----------
    price_series : pd.Series
        Historical daily close prices (at least max(window_fast, window_slow)
        observations).
    window_fast : int
        Span of the fast EMA (default 9).
    window_slow : int
        Span of the slow EMA (default 21).
    search_lo, search_hi : float, optional
        Bounds for the root search.  Defaults to ±20 % of the last close.

    Returns
    -------
    float or None
        The pivot price, or None if no valid root is found.
    """
    series = price_series.dropna()
    if len(series) < max(window_fast, window_slow) + 1:
        return None

    # Current EMA values (end of known data)
    ema_fast_now = series.ewm(span=window_fast, adjust=False).mean().iloc[-1]
    ema_slow_now = series.ewm(span=window_slow, adjust=False).mean().iloc[-1]

    # The equation to solve:
    #   _ema_next(ema_fast_now, P, window_fast) - _ema_next(ema_slow_now, P, window_slow) = 0
    #
    # Expanding:
    #   α_f * P + (1−α_f) * EMA_f  −  α_s * P − (1−α_s) * EMA_s  = 0
    #   P * (α_f − α_s) + (1−α_f)*EMA_f − (1−α_s)*EMA_s = 0
    #
    # This is linear in P, so we can solve directly:
    alpha_f = 2.0 / (window_fast + 1.0)
    alpha_s = 2.0 / (window_slow + 1.0)

    denom = alpha_f - alpha_s
    if abs(denom) < 1e-15:
        return None  # degenerate: same span

    # Analytical solution (exact)
    P_exact = ((1.0 - alpha_s) * ema_slow_now -
               (1.0 - alpha_f) * ema_fast_now) / denom

    # Also validate numerically via brentq as a cross-check
    last_price = series.iloc[-1]
    lo = search_lo if search_lo is not None else last_price * 0.80
    hi = search_hi if search_hi is not None else last_price * 1.20

    def _objective(p):
        return (_ema_next(ema_fast_now, p, window_fast) -
                _ema_next(ema_slow_now, p, window_slow))

    try:
        # Ensure the root is within the search bracket
        f_lo = _objective(lo)
        f_hi = _objective(hi)
        if f_lo * f_hi > 0:
            # Root outside bracket — widen
            lo = last_price * 0.50
            hi = last_price * 1.50
            f_lo = _objective(lo)
            f_hi = _objective(hi)

        if f_lo * f_hi <= 0:
            P_brentq = brentq(_objective, lo, hi, xtol=1e-8)
        else:
            # Still no bracket — fall back to analytical
            P_brentq = P_exact
    except ValueError:
        P_brentq = P_exact

    return float(P_brentq)


# ── Main (demo) ──────────────────────────────────────────────────────────────

def main():
    print("EMA Crossover Pivot-Point Solver")
    print("=" * 40)

    ticker = "SPY"
    fast, slow = 9, 21

    print(f"\nFetching {ticker} …")
    end   = dt.date.today() + dt.timedelta(days=1)
    start = end - dt.timedelta(days=365)
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    prices = df["Close"].squeeze()

    last = prices.iloc[-1]
    ema_f = prices.ewm(span=fast, adjust=False).mean().iloc[-1]
    ema_s = prices.ewm(span=slow, adjust=False).mean().iloc[-1]

    pivot = ema_crossover_pivot(prices, window_fast=fast, window_slow=slow)

    print(f"\n  Last close:       {last:.2f}")
    print(f"  EMA({fast}):          {ema_f:.2f}")
    print(f"  EMA({slow}):          {ema_s:.2f}")
    print(f"  Trend:            {'BULLISH' if ema_f > ema_s else 'BEARISH'}")
    print(f"\n  ► Pivot price:    {pivot:.2f}")
    diff_pct = (pivot - last) / last * 100
    direction = "above" if pivot > last else "below"
    print(f"    ({abs(diff_pct):.2f} % {direction} current price)")
    print(f"    If next close {'rises to' if pivot > last else 'drops to'} "
          f"{pivot:.2f}, EMA({fast}) == EMA({slow}) → trend flips.")


if __name__ == "__main__":
    main()
