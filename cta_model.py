#!/usr/bin/env python3
"""
CTA Position Sizing Model
==========================
Trend-following position calculator with a cross-asset correlation penalty.

Key feature:
  If 21-day rolling correlation between SPY and ZB=F (Treasury Bond futures)
  turns positive, equity exposure is reduced by an additional 10%.  This
  reflects the loss of the equity/bond diversification hedge typical of a
  'higher-for-longer' inflation regime where stocks and bonds sell off
  together.

Usage:
    python cta_model.py
"""

import warnings
warnings.filterwarnings("ignore")

import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf


# ── Configuration ────────────────────────────────────────────────────────────

ASSETS = {
    "SPY":  "SPY",      # S&P 500 equity exposure
    "ZB":   "ZB=F",     # 30-year Treasury bond futures
    "GC":   "GC=F",     # Gold futures
    "CL":   "CL=F",     # Crude oil futures
}

LOOKBACK_YEARS  = 2
TREND_FAST      = 20        # fast EMA window  (days)
TREND_SLOW      = 60        # slow EMA window  (days)
CORR_WINDOW     = 21        # rolling correlation window
CORR_PENALTY    = 0.10      # 10 % reduction when corr(SPY, ZB) > 0
BASE_RISK_PCT   = 0.02      # 2 % annualised risk budget per asset
VOL_WINDOW      = 20        # realised-vol lookback


# ── Data ─────────────────────────────────────────────────────────────────────

def fetch_prices() -> pd.DataFrame:
    """Pull daily close prices for all CTA assets."""
    end   = dt.date.today() + dt.timedelta(days=1)
    start = end - dt.timedelta(days=int(365.25 * LOOKBACK_YEARS) + 60)

    frames = {}
    for name, ticker in ASSETS.items():
        print(f"  Fetching {name:>4s} ({ticker}) …")
        try:
            df = yf.download(ticker, start=start, end=end,
                             progress=False, auto_adjust=True)
            if df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            frames[name] = df["Close"].squeeze()
        except Exception as exc:
            print(f"    ⚠ {exc}")

    prices = pd.DataFrame(frames).sort_index().ffill()
    return prices


# ── Trend Signal ─────────────────────────────────────────────────────────────

def trend_signal(prices: pd.DataFrame) -> pd.DataFrame:
    """
    +1 = long (fast EMA > slow EMA), −1 = short, 0 = flat.
    """
    signals = pd.DataFrame(index=prices.index)
    for col in prices.columns:
        fast = prices[col].ewm(span=TREND_FAST, adjust=False).mean()
        slow = prices[col].ewm(span=TREND_SLOW, adjust=False).mean()
        sig  = pd.Series(0, index=prices.index)
        sig[fast > slow] = 1
        sig[fast < slow] = -1
        signals[col] = sig
    return signals


# ── Volatility Sizing ────────────────────────────────────────────────────────

def inverse_vol_weights(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Risk-parity-like sizing: allocate inversely proportional to each
    asset's realised volatility so that each contributes roughly equal
    risk.
    """
    log_ret = np.log(prices / prices.shift(1))
    vol = log_ret.rolling(VOL_WINDOW).std() * np.sqrt(252)
    inv = 1.0 / vol.replace(0, np.nan)
    weights = inv.div(inv.sum(axis=1), axis=0)
    return weights


# ── Correlation Penalty ──────────────────────────────────────────────────────

def correlation_penalty(prices: pd.DataFrame) -> pd.Series:
    """
    Returns a daily multiplier for **equity exposure** (0.90 or 1.00).

    When the 21-day rolling correlation between SPY and ZB=F turns
    positive, the diversification hedge has broken down (inflation
    regime) → reduce equity weight by an additional 10 %.
    """
    if "SPY" not in prices.columns or "ZB" not in prices.columns:
        return pd.Series(1.0, index=prices.index)

    spy_ret = np.log(prices["SPY"] / prices["SPY"].shift(1))
    zb_ret  = np.log(prices["ZB"]  / prices["ZB"].shift(1))
    roll_corr = spy_ret.rolling(CORR_WINDOW).corr(zb_ret)

    # Penalty: if corr > 0, multiply equity exposure by (1 - 0.10)
    penalty = pd.Series(1.0, index=prices.index)
    penalty[roll_corr > 0] = 1.0 - CORR_PENALTY
    return penalty


# ── Position Calculator ──────────────────────────────────────────────────────

def calculate_positions(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily position sizes for each CTA asset.

    Position = trend_signal × inverse_vol_weight × correlation_adjustment

    The correlation penalty only applies to SPY (equity leg).  When the
    21-day corr(SPY, ZB=F) > 0, SPY weight is reduced by 10 %.
    """
    signals = trend_signal(prices)
    weights = inverse_vol_weights(prices)
    penalty = correlation_penalty(prices)

    positions = signals * weights

    # Apply the correlation penalty to the equity column only
    if "SPY" in positions.columns:
        positions["SPY"] = positions["SPY"] * penalty

    # Scale so total absolute exposure ≤ 1.0
    abs_total = positions.abs().sum(axis=1).replace(0, np.nan)
    positions = positions.div(abs_total, axis=0).fillna(0)

    return positions


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("CTA Position Sizing Model")
    print("=" * 40)

    print("\n[1/3] Fetching asset prices …")
    prices = fetch_prices()

    print(f"\n[2/3] Computing positions ({len(prices)} days) …")
    positions = calculate_positions(prices)

    # Show the latest snapshot
    latest = positions.dropna().iloc[-1]
    penalty_today = correlation_penalty(prices).iloc[-1]

    print("\n[3/3] Latest positions:")
    for asset, pos in latest.items():
        direction = "LONG" if pos > 0 else ("SHORT" if pos < 0 else "FLAT")
        print(f"  {asset:>4s}:  {pos:+.4f}  ({direction})")

    print(f"\n  Equity corr penalty active: "
          f"{'YES  (−10 %)' if penalty_today < 1.0 else 'NO'}")

    # Summary table
    print("\n── Position History (last 5 days) ──")
    print(positions.tail().round(4).to_string())


if __name__ == "__main__":
    main()
