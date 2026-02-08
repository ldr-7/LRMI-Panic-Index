#!/usr/bin/env python3
"""
US Panic Index Dashboard  –  Cross-Asset Risk Appetite Edition
==============================================================
A composite market stress indicator (0–10) built from 8 cross-asset
signals and displayed with a Bloomberg Terminal aesthetic.

Components (8 signals, equally weighted):
  ── Volatility / Tail-Risk ──
  1. Equity Volatility    – VIX Index (^VIX)                  [↑ = panic]
  2. Treasury Volatility  – 20-day rolling vol of TLT returns  [↑ = panic]
  3. Equity Tail Risk     – CBOE SKEW Index (^SKEW)            [↑ = panic]

  ── Credit ──
  4. HY Credit Stress     – HYG price (inverted)               [↓ = panic]
  5. Credit Spreads       – LQD / IEF ratio                    [↓ = panic]

  ── Cross-Asset Risk Appetite ──
  6. Forex Risk-On/Off    – AUD/JPY (AUDJPY=X)                 [↓ = panic]
  7. Equity Beta Appetite – SPHB / SPLV ratio                   [↓ = panic]
  8. Growth Expectations  – Copper / Gold  (HG=F / GC=F)       [↓ = panic]

Methodology:
  1. Fetch ~2 years of daily data for each ticker via yfinance.
  2. Derive component series & compute 60-day rolling Z-scores.
  3. Invert Z-scores where "higher = more panic" so that ALL signals
     share the convention "higher Z = more stress".
  4. Average the 8 standardised signals.
  5. Apply a 10-day EMA to smooth daily noise.
  6. Soft-scale to 0–10:  Z=0 → 5.0,  Z=+2 → 9.0,  Z=−2 → 1.0.
  7. Render in Bloomberg terminal style with sentiment label.
"""

import warnings
warnings.filterwarnings("ignore")

import datetime as dt
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker


# ── 1. CONFIGURATION ────────────────────────────────────────────────────────

# Raw tickers to pull from yfinance
TICKERS = {
    "VIX":   "^VIX",      # equity implied vol
    "TLT":   "TLT",       # long-treasury ETF  → derive rolling vol
    "SKEW":  "^SKEW",     # tail-risk
    "HYG":   "HYG",       # high-yield credit
    "LQD":   "LQD",       # investment-grade corporate bonds
    "IEF":   "IEF",       # 7-10yr Treasury ETF
    "AUDJPY": "AUDJPY=X", # forex risk-on/off
    "SPHB":  "SPHB",      # S&P 500 High-Beta ETF
    "SPLV":  "SPLV",      # S&P 500 Low-Volatility ETF
    "HG":    "HG=F",      # copper futures
    "GC":    "GC=F",      # gold futures
}

ROLLING_WINDOW = 60         # ~3-month rolling Z-score window
TLT_VOL_WINDOW = 20         # 20-day rolling std-dev for MOVE proxy
EMA_SPAN       = 10         # 10-day EMA smoothing on final composite
LOOKBACK_YEARS = 2          # data fetch window

# Display window
DISPLAY_START = "2025-02-06"
DISPLAY_END   = "2026-02-06"

# Stress threshold line
STRESS_LEVEL = 9.2

OUTPUT_FILE = "us_panic_index.png"


# ── 2. DATA FETCHING ────────────────────────────────────────────────────────

def fetch_data() -> pd.DataFrame:
    """Download price data from Yahoo Finance and return a combined DataFrame."""
    end_date   = dt.date.today() + dt.timedelta(days=1)
    start_date = end_date - dt.timedelta(days=int(365.25 * LOOKBACK_YEARS) + 90)

    frames = {}
    for name, ticker in TICKERS.items():
        print(f"  Fetching {name:>6s} ({ticker}) …")
        try:
            df = yf.download(ticker, start=start_date, end=end_date,
                             progress=False, auto_adjust=True)
            if df.empty:
                print(f"    ⚠ No data for {ticker}")
                continue
            # Handle multi-level columns from yfinance
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            frames[name] = df["Close"].squeeze()
        except Exception as e:
            print(f"    ⚠ Error fetching {ticker}: {e}")

    combined = pd.DataFrame(frames)
    combined.index = pd.to_datetime(combined.index)
    combined = combined.sort_index()
    return combined


# ── 3. PANIC INDEX CALCULATION ───────────────────────────────────────────────

def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """Compute rolling Z-score with min_periods = window // 3."""
    m = series.rolling(window, min_periods=max(window // 3, 10)).mean()
    s = series.rolling(window, min_periods=max(window // 3, 10)).std()
    return ((series - m) / s).clip(-3, 3)


def compute_panic_index(raw: pd.DataFrame) -> pd.Series:
    """
    Build the 8-factor Cross-Asset Panic Index using soft scaling.

    Convention after inversion: higher Z = higher stress / panic.
    """
    signals = pd.DataFrame(index=raw.index)

    # ────────────────────────────────────────────────────────────────
    # SIGNAL 1 – VIX  (higher = more panic → invert Z later)
    # ────────────────────────────────────────────────────────────────
    if "VIX" in raw.columns:
        signals["VIX"] = _rolling_zscore(raw["VIX"], ROLLING_WINDOW)

    # ────────────────────────────────────────────────────────────────
    # SIGNAL 2 – Treasury Vol proxy  (higher = more panic → invert)
    # ────────────────────────────────────────────────────────────────
    if "TLT" in raw.columns:
        tlt_ret = np.log(raw["TLT"] / raw["TLT"].shift(1))
        tlt_vol = tlt_ret.rolling(TLT_VOL_WINDOW).std() * np.sqrt(252)
        signals["TLT_Vol"] = _rolling_zscore(tlt_vol, ROLLING_WINDOW)

    # ────────────────────────────────────────────────────────────────
    # SIGNAL 3 – SKEW  (higher = more tail risk → invert)
    # ────────────────────────────────────────────────────────────────
    if "SKEW" in raw.columns:
        signals["SKEW"] = _rolling_zscore(raw["SKEW"], ROLLING_WINDOW)

    # ────────────────────────────────────────────────────────────────
    # SIGNAL 4 – HYG  (lower price = wider spreads = panic)
    #            Already risk-off when price falls, Z naturally neg.
    #            We want "higher Z = panic", so *invert* the price Z.
    # ────────────────────────────────────────────────────────────────
    if "HYG" in raw.columns:
        signals["HYG"] = -_rolling_zscore(raw["HYG"], ROLLING_WINDOW)

    # ────────────────────────────────────────────────────────────────
    # SIGNAL 5 – Credit Spreads: LQD / IEF  (lower = wider spreads)
    #            Invert so higher Z = more stress.
    # ────────────────────────────────────────────────────────────────
    if "LQD" in raw.columns and "IEF" in raw.columns:
        credit_ratio = raw["LQD"] / raw["IEF"]
        signals["Credit"] = -_rolling_zscore(credit_ratio, ROLLING_WINDOW)

    # ────────────────────────────────────────────────────────────────
    # SIGNAL 6 – AUD/JPY  (lower = risk-off → invert)
    # ────────────────────────────────────────────────────────────────
    if "AUDJPY" in raw.columns:
        signals["AUDJPY"] = -_rolling_zscore(raw["AUDJPY"], ROLLING_WINDOW)

    # ────────────────────────────────────────────────────────────────
    # SIGNAL 7 – High-Beta / Low-Vol  (lower = risk-off → invert)
    # ────────────────────────────────────────────────────────────────
    if "SPHB" in raw.columns and "SPLV" in raw.columns:
        eq_ratio = raw["SPHB"] / raw["SPLV"]
        signals["EqBeta"] = -_rolling_zscore(eq_ratio, ROLLING_WINDOW)

    # ────────────────────────────────────────────────────────────────
    # SIGNAL 8 – Copper / Gold  (lower = weaker growth → invert)
    # ────────────────────────────────────────────────────────────────
    if "HG" in raw.columns and "GC" in raw.columns:
        growth_ratio = raw["HG"] / raw["GC"]
        signals["Growth"] = -_rolling_zscore(growth_ratio, ROLLING_WINDOW)

    n_signals = signals.shape[1]
    print(f"    Active signals: {n_signals}  ({', '.join(signals.columns)})")

    # ── Average of standardised signals ──
    composite = signals.mean(axis=1)

    # ── 10-day EMA to smooth ticker noise ──
    composite = composite.ewm(span=EMA_SPAN, adjust=False).mean()

    # ── Soft scaling ──
    # Z = 0 → 5.0 (neutral),  Z = +2 → 9.0,  Z = −2 → 1.0
    panic = 5.0 + 2.0 * composite

    panic.name = "US Panic Index"
    return panic


# ── 4. CHART RENDERING (Bloomberg Style) ────────────────────────────────────

def render_chart(panic: pd.Series, output: str = OUTPUT_FILE):
    """Generate a Bloomberg-terminal-style chart and save to *output*."""

    # Trim to display window
    mask = (panic.index >= pd.Timestamp(DISPLAY_START)) & \
           (panic.index <= pd.Timestamp(DISPLAY_END))
    series = panic.loc[mask].dropna()

    if series.empty:
        print("No data in the display window — chart not generated.")
        return

    # Summary statistics for the visible window
    stat_high = series.max()
    stat_low  = series.min()
    stat_avg  = series.mean()
    stat_last = series.iloc[-1]
    stat_std  = series.std()

    # 1-day change
    if len(series) >= 2:
        stat_chg = series.iloc[-1] - series.iloc[-2]
    else:
        stat_chg = 0.0

    # ── Figure setup ──
    fig, ax = plt.subplots(figsize=(14, 7.5), facecolor="#000000")
    ax.set_facecolor("#000000")

    # ── Plot the panic line (zorder=5 keeps it above the grid) ──
    ax.plot(series.index, series.values,
            color="#FFFFFF", linewidth=1.5, solid_capstyle="round", zorder=5)

    # ── Red stress threshold ──
    ax.axhline(y=STRESS_LEVEL, color="#FF0000", linewidth=1.0,
               linestyle="-", zorder=3)

    # ── Grid ──
    ax.grid(True, which="major", color="#333333", linewidth=0.5,
            linestyle=":", zorder=1)
    ax.tick_params(axis="both", which="minor", length=0)

    # ── Y-axis (right side, 0.5 increments) ──
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.set_ylim(0.5, 10.0)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.5))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.1f"))
    ax.tick_params(axis="y", colors="#CCCCCC", labelsize=9, direction="in")

    # ── X-axis formatting ──
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.tick_params(axis="x", colors="#CCCCCC", labelsize=9)

    # Remove tick marks but keep labels
    ax.tick_params(axis="both", length=0)

    # Spine colours
    for spine in ax.spines.values():
        spine.set_color("#444444")

    # ── Title (top centre, Bloomberg style) ──
    ax.set_title("Panic Index", fontsize=14, color="#CCCCCC",
                 fontfamily="sans-serif", fontweight="normal", pad=20)

    # ── Sentiment label (top-left, inside axes) ──
    if stat_last > 8.0:
        sentiment_text  = "EXTREME PANIC"
        sentiment_color = "#FF0000"
    elif stat_last < 2.0:
        sentiment_text  = "EUPHORIA / GREED"
        sentiment_color = "#00FF00"
    else:
        sentiment_text  = "NEUTRAL / STABLE"
        sentiment_color = "#FFFFFF"

    ax.text(0.02, 0.95, sentiment_text,
            transform=ax.transAxes, fontsize=12, fontweight="bold",
            color=sentiment_color, fontfamily="monospace",
            va="top", ha="left", zorder=10)

    # ── Date range labels (top-left / top-right of figure) ──
    date_start_label = series.index[0].strftime("%-d%b%Y")
    date_end_label   = series.index[-1].strftime("%-d%b%Y")

    fig.text(0.09, 0.945, f"\u251C-{date_start_label}\u2014",
             fontsize=9, color="#CCCCCC", fontfamily="monospace",
             ha="left", va="top")
    fig.text(0.91, 0.945, f"\u2014{date_end_label}-\u2524",
             fontsize=9, color="#CCCCCC", fontfamily="monospace",
             ha="right", va="top")

    # ── Bottom legend & stats (Bloomberg footer style) ──
    footer_base = 0.065
    row_gap = 0.025
    lx = 0.08  # left margin for footer

    # Row 1: legend swatch + "US Panic Index <last>" ... then header labels
    fig.text(lx, footer_base, "\u2014",
             fontsize=12, color="#FFFFFF", fontfamily="monospace",
             ha="left", va="center", fontweight="bold")
    fig.text(lx + 0.02, footer_base,
             f" US Panic Index  {stat_last:.2f}",
             fontsize=9, color="#CCCCCC", fontfamily="monospace",
             ha="left", va="center")

    # Header labels for stats (incl. updated "Last" with 1d change)
    header_x_start = 0.38
    headers = ["High", "Low", "Avg.", "Last", "StdDev"]
    header_spacing = 0.115
    for i, h in enumerate(headers):
        fig.text(header_x_start + i * header_spacing, footer_base, h,
                 fontsize=9, color="#CCCCCC", fontfamily="monospace",
                 ha="center", va="center")

    # Row 2: stat values underneath the header labels
    # "Last" column: show value + 1-day change, turn red if > 9.0
    chg_sign = "+" if stat_chg >= 0 else ""
    last_str = f"{stat_last:.2f} ({chg_sign}{stat_chg:.2f})"

    values     = [f"{stat_high:.2f}", f"{stat_low:.2f}", f"{stat_avg:.1f}",
                  last_str, f"{stat_std:.1f}"]
    val_colors = ["#CCCCCC"] * 5
    if stat_last > 9.0:
        val_colors[3] = "#FF0000"

    for i, (v, vc) in enumerate(zip(values, val_colors)):
        fig.text(header_x_start + i * header_spacing, footer_base - row_gap, v,
                 fontsize=9, color=vc, fontfamily="monospace",
                 ha="center", va="center")

    plt.subplots_adjust(left=0.05, right=0.94, top=0.90, bottom=0.14)

    fig.savefig(output, dpi=180, facecolor="#000000", bbox_inches="tight")
    plt.close(fig)
    print(f"\n✓ Chart saved → {output}")


# ── 5. MAIN ─────────────────────────────────────────────────────────────────

def main():
    print("US Panic Index Dashboard  ·  Cross-Asset Risk Appetite")
    print("=" * 55)

    print("\n[1/3] Downloading market data …")
    raw = fetch_data()

    print(f"\n[2/3] Computing Panic Index ({len(raw)} trading days) …")
    panic = compute_panic_index(raw)

    print(f"\n[3/3] Rendering Bloomberg-style chart …")
    render_chart(panic)


if __name__ == "__main__":
    main()
