#!/usr/bin/env python3
"""
Gamma Exposure (GEX) Calculator
================================
Computes the Net Gamma Exposure across all listed options strikes for a
given equity ticker using per-strike implied volatility from yfinance.

Key design decision:
  Each strike's Gamma is calculated using **its own individual implied
  volatility** (from yfinance's option chain), NOT a single global
  average IV.  This produces more accurate GEX profiles, especially
  in the wings where skew is steep.

GEX formula per strike:
  Γ_dollar = γ(S, K, σ_K, T, r) × OI × 100 × S²  × 0.01

  where γ is the Black-Scholes gamma using the per-strike IV σ_K.

Net GEX = Σ (call_GEX) − Σ (put_GEX)
  (Market-maker convention: they are short gamma on puts, long on calls.)

Usage:
    python gex_calculator.py           # defaults to SPY
    python gex_calculator.py AAPL
"""

import warnings
warnings.filterwarnings("ignore")

import sys
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm


# ── Black-Scholes Gamma ──────────────────────────────────────────────────────

def bs_gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """
    Black-Scholes Gamma for a European option.

    Parameters
    ----------
    S     : Spot price
    K     : Strike price
    T     : Time to expiry (years, must be > 0)
    r     : Risk-free rate (annualised)
    sigma : Implied volatility (annualised, per-strike)

    Returns
    -------
    float : Gamma (∂²C/∂S²)
    """
    if T <= 0 or sigma <= 0 or S <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


# ── GEX Calculation ──────────────────────────────────────────────────────────

def compute_gex(
    ticker: str = "SPY",
    risk_free_rate: float = 0.05,
    num_expirations: int = 4,
) -> pd.DataFrame:
    """
    Compute per-strike Net Gamma Exposure for the nearest *num_expirations*
    expiry dates.

    Returns a DataFrame with columns:
        strike, expiry, call_gamma, put_gamma, call_oi, put_oi,
        call_iv, put_iv, call_gex, put_gex, net_gex
    """
    tk = yf.Ticker(ticker)

    # Current spot price
    hist = tk.history(period="1d")
    if hist.empty:
        raise ValueError(f"Cannot fetch spot price for {ticker}")
    spot = float(hist["Close"].iloc[-1])

    expirations = tk.options[:num_expirations]
    if not expirations:
        raise ValueError(f"No options expirations found for {ticker}")

    rows = []
    for exp_str in expirations:
        chain = tk.option_chain(exp_str)

        # Time to expiry in years
        exp_date = pd.Timestamp(exp_str)
        T = max((exp_date - pd.Timestamp.now()).days / 365.25, 1 / 365.25)

        # ── Calls ──
        calls = chain.calls
        for _, row in calls.iterrows():
            K  = float(row["strike"])
            oi_raw = row.get("openInterest", 0)
            iv_raw = row.get("impliedVolatility", 0)
            oi = int(oi_raw) if pd.notna(oi_raw) else 0
            iv = float(iv_raw) if pd.notna(iv_raw) else 0.0
            if oi == 0 or iv <= 0:
                continue
            gamma = bs_gamma(spot, K, T, risk_free_rate, iv)
            gex   = gamma * oi * 100 * spot ** 2 * 0.01
            rows.append({
                "strike": K, "expiry": exp_str, "type": "call",
                "oi": oi, "iv": iv, "gamma": gamma, "gex": gex,
            })

        # ── Puts ──
        puts = chain.puts
        for _, row in puts.iterrows():
            K  = float(row["strike"])
            oi_raw = row.get("openInterest", 0)
            iv_raw = row.get("impliedVolatility", 0)
            oi = int(oi_raw) if pd.notna(oi_raw) else 0
            iv = float(iv_raw) if pd.notna(iv_raw) else 0.0
            if oi == 0 or iv <= 0:
                continue
            gamma = bs_gamma(spot, K, T, risk_free_rate, iv)
            gex   = gamma * oi * 100 * spot ** 2 * 0.01
            rows.append({
                "strike": K, "expiry": exp_str, "type": "put",
                "oi": oi, "iv": iv, "gamma": gamma, "gex": -gex,
            })

    df = pd.DataFrame(rows)
    return df, spot


def summarise_gex(df: pd.DataFrame, spot: float) -> dict:
    """Aggregate GEX into headline numbers."""
    net_gex     = df["gex"].sum()
    call_gex    = df.loc[df["type"] == "call", "gex"].sum()
    put_gex     = df.loc[df["type"] == "put",  "gex"].sum()

    # Strike with largest absolute GEX (the "pin")
    by_strike = df.groupby("strike")["gex"].sum()
    pin_strike = by_strike.abs().idxmax() if len(by_strike) > 0 else None

    # Flip point: strike where net GEX crosses zero
    cum = by_strike.sort_index().cumsum()
    sign_changes = cum * cum.shift(1) < 0
    flip_strike = sign_changes.idxmax() if sign_changes.any() else None

    return {
        "spot":        spot,
        "net_gex":     net_gex,
        "call_gex":    call_gex,
        "put_gex":     put_gex,
        "pin_strike":  pin_strike,
        "flip_strike": flip_strike,
        "n_strikes":   df["strike"].nunique(),
        "n_expiries":  df["expiry"].nunique(),
    }


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    ticker = sys.argv[1] if len(sys.argv) > 1 else "SPY"

    print(f"Gamma Exposure (GEX) Calculator  –  {ticker}")
    print("=" * 50)

    print(f"\n[1/2] Fetching option chains …")
    df, spot = compute_gex(ticker, num_expirations=4)

    print(f"[2/2] Aggregating …")
    summary = summarise_gex(df, spot)

    print(f"\n── {ticker} GEX Summary ──")
    print(f"  Spot:            {summary['spot']:.2f}")
    print(f"  Net GEX:         {summary['net_gex']:>14,.0f}")
    print(f"    Call GEX:      {summary['call_gex']:>14,.0f}")
    print(f"    Put GEX:       {summary['put_gex']:>14,.0f}")
    print(f"  GEX Pin Strike:  {summary['pin_strike']}")
    print(f"  GEX Flip Strike: {summary['flip_strike']}")
    print(f"  Strikes:         {summary['n_strikes']}")
    print(f"  Expirations:     {summary['n_expiries']}")

    regime = "POSITIVE (dealer long γ → mean-reverting)" if summary["net_gex"] > 0 \
             else "NEGATIVE (dealer short γ → trend-amplifying)"
    print(f"\n  Gamma Regime:    {regime}")

    # Per-strike profile (top 10 by absolute GEX)
    by_strike = df.groupby("strike")["gex"].sum().sort_values(key=abs, ascending=False)
    print(f"\n── Top 10 Strikes by |GEX| ──")
    for strike, gex in by_strike.head(10).items():
        bar = "█" * int(min(abs(gex) / by_strike.abs().max() * 30, 30))
        sign = "+" if gex > 0 else ""
        print(f"  {strike:>8.1f}  {sign}{gex:>14,.0f}  {bar}")


if __name__ == "__main__":
    main()
