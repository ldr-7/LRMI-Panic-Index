#!/usr/bin/env python3
"""
US Panic Index Dashboard
========================
A composite market stress indicator displayed in a Bloomberg Terminal aesthetic.

Components (equally weighted):
  1. Equity Volatility   – VIX Index (^VIX)
  2. Treasury Volatility  – Rolling 20-day std-dev of TLT returns (MOVE proxy)
  3. Credit Stress        – Inverted HYG price Z-score (high-yield spread proxy)
  4. Equity Tail Risk     – CBOE SKEW Index (^SKEW)

Methodology:
  • Fetch ~2 years of daily data for each ticker.
  • Compute 252-day rolling Z-scores for each series.
  • Average the Z-scores into a Composite Stress Score.
  • Min-max scale the composite to a 0–10 range over the full history.
  • Plot the last ~1 year (Feb 2025 → Feb 2026) in Bloomberg style.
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

TICKERS = {
    "VIX":  "^VIX",   # equity volatility
    "TLT":  "TLT",    # treasury vol proxy (we'll derive rolling vol)
    "HYG":  "HYG",    # credit stress (inverted)
    "SKEW": "^SKEW",  # tail-risk
}

ROLLING_WINDOW = 252        # 1-year rolling Z-score window
TLT_VOL_WINDOW = 20         # 20-day rolling std-dev for MOVE proxy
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
    start_date = end_date - dt.timedelta(days=int(365.25 * LOOKBACK_YEARS) + 60)

    frames = {}
    for name, ticker in TICKERS.items():
        print(f"  Fetching {name} ({ticker}) …")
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

def compute_panic_index(raw: pd.DataFrame) -> pd.Series:
    """
    Build the composite Panic Index (0-10 scale).

    Steps:
      1. Derive component series (TLT → rolling vol, HYG → inverted).
      2. Compute 252-day rolling Z-scores.
      3. Average Z-scores.
      4. Min-max scale to [0, 10] within the display window.
    """
    components = pd.DataFrame(index=raw.index)

    # --- VIX: use directly (higher = more stress) ---
    if "VIX" in raw.columns:
        components["VIX"] = raw["VIX"]

    # --- TLT → MOVE proxy: 20-day rolling std-dev of log returns ---
    if "TLT" in raw.columns:
        tlt_ret = np.log(raw["TLT"] / raw["TLT"].shift(1))
        components["MOVE_proxy"] = tlt_ret.rolling(TLT_VOL_WINDOW).std() * np.sqrt(252)

    # --- HYG: invert (lower price = wider spreads = more stress) ---
    if "HYG" in raw.columns:
        components["HYG_inv"] = -raw["HYG"]  # invert so higher = more stress

    # --- SKEW: use directly (higher = more tail risk) ---
    if "SKEW" in raw.columns:
        components["SKEW"] = raw["SKEW"]

    # Rolling Z-scores (clipped to ±3 to prevent single-event domination)
    z_scores = pd.DataFrame(index=components.index)
    for col in components.columns:
        series = components[col].dropna()
        roll_mean = series.rolling(ROLLING_WINDOW, min_periods=60).mean()
        roll_std  = series.rolling(ROLLING_WINDOW, min_periods=60).std()
        z = (series - roll_mean) / roll_std
        z = z.clip(-3, 3)  # standard practice to bound extreme outliers
        z_scores[col] = z

    # Composite: average of available Z-scores
    composite = z_scores.mean(axis=1)

    # Min-max scale to 0–10 using the display window for scaling
    # This ensures the full 0-10 range is utilised in the visible chart
    display_mask = (composite.index >= pd.Timestamp(DISPLAY_START)) & \
                   (composite.index <= pd.Timestamp(DISPLAY_END))
    display_composite = composite.loc[display_mask].dropna()

    if len(display_composite) > 0:
        c_min = display_composite.min()
        c_max = display_composite.max()
    else:
        c_min = composite.min()
        c_max = composite.max()

    if c_max == c_min:
        panic = composite * 0 + 5  # flat fallback
    else:
        panic = 10.0 * (composite - c_min) / (c_max - c_min)

    # Clip to 0-10 range
    panic = panic.clip(0, 10)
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
    stat_high  = series.max()
    stat_low   = series.min()
    stat_avg   = series.mean()
    stat_last  = series.iloc[-1]
    stat_std   = series.std()

    # ── Figure setup ──
    fig, ax = plt.subplots(figsize=(14, 7.5), facecolor="#000000")
    ax.set_facecolor("#000000")

    # ── Plot the panic line ──
    ax.plot(series.index, series.values,
            color="#FFFFFF", linewidth=1.5, solid_capstyle="round")

    # ── Red stress threshold ──
    ax.axhline(y=STRESS_LEVEL, color="#FF0000", linewidth=1.0, linestyle="-")

    # ── Grid ──
    ax.grid(True, which="major", color="#333333", linewidth=0.5, linestyle=":")
    ax.tick_params(axis="both", which="minor", length=0)

    # ── Y-axis (right side, 0.5 increments) ──
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.set_ylim(1.0, 10.0)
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

    # ── Date range labels (top-left / top-right) ──
    date_start_label = series.index[0].strftime("%-d%b%Y")
    date_end_label   = series.index[-1].strftime("%-d%b%Y")

    fig.text(0.09, 0.945, f"\u251C-{date_start_label}\u2014",
             fontsize=9, color="#CCCCCC", fontfamily="monospace",
             ha="left", va="top")
    fig.text(0.91, 0.945, f"\u2014{date_end_label}-\u2524",
             fontsize=9, color="#CCCCCC", fontfamily="monospace",
             ha="right", va="top")

    # ── Bottom legend & stats (Bloomberg footer style) ──
    # Two-row footer: Row 1 = legend line + labels, Row 2 = values
    footer_base = 0.065
    row_gap = 0.025
    lx = 0.10  # left margin for footer

    # Row 1: legend swatch + "US Panic Index <last>" ... then header labels
    fig.text(lx, footer_base, "\u2014",
             fontsize=12, color="#FFFFFF", fontfamily="monospace",
             ha="left", va="center", fontweight="bold")
    fig.text(lx + 0.02, footer_base,
             f" US Panic Index  {stat_last:.2f}",
             fontsize=9, color="#CCCCCC", fontfamily="monospace",
             ha="left", va="center")

    # Header labels for stats
    header_x_start = 0.40
    headers = ["High", "Low", "Avg.", "Last", "StdDev"]
    header_spacing = 0.105
    for i, h in enumerate(headers):
        fig.text(header_x_start + i * header_spacing, footer_base, h,
                 fontsize=9, color="#CCCCCC", fontfamily="monospace",
                 ha="center", va="center")

    # Row 2: stat values underneath the header labels
    values = [f"{stat_high:.2f}", f"{stat_low:.2f}", f"{stat_avg:.1f}",
              f"{stat_last:.2f}", f"{stat_std:.0f}"]
    for i, v in enumerate(values):
        fig.text(header_x_start + i * header_spacing, footer_base - row_gap, v,
                 fontsize=9, color="#CCCCCC", fontfamily="monospace",
                 ha="center", va="center")

    plt.subplots_adjust(left=0.05, right=0.94, top=0.90, bottom=0.14)

    fig.savefig(output, dpi=180, facecolor="#000000", bbox_inches="tight")
    plt.close(fig)
    print(f"\n✓ Chart saved → {output}")


# ── 5. MAIN ─────────────────────────────────────────────────────────────────

def main():
    print("US Panic Index Dashboard")
    print("=" * 40)

    print("\n[1/3] Downloading market data …")
    raw = fetch_data()

    print(f"\n[2/3] Computing Panic Index ({len(raw)} trading days) …")
    panic = compute_panic_index(raw)

    print(f"\n[3/3] Rendering Bloomberg-style chart …")
    render_chart(panic)


if __name__ == "__main__":
    main()
