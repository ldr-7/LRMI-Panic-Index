#!/usr/bin/env python3
"""
US Panic Index Dashboard  –  Short-Term Sentiment Edition
==========================================================
A composite market stress indicator (0–10) built from 8 cross-asset
signals using rolling 21-day percentile ranking with non-linear stress
amplification and forced-selling-sensitive weighting.

Components & Weights:
  ── 60 % Forced-Selling Sensitive (VIX + HYG) ──
  1. Equity Volatility    – VIX Index (^VIX)            30 %   [↑ = panic]
  4. HY Credit Stress     – HYG price (inverted)        30 %   [↓ = panic]

  ── 20 % Volatility / Tail-Risk ──
  2. Treasury Volatility  – 20-day rolling vol of TLT   10 %   [↑ = panic]
  3. Equity Tail Risk     – CBOE SKEW Index (^SKEW)     10 %   [↑ = panic]

  ── 20 % Risk Sentiment & Macro ──
  5. Credit Spreads       – LQD / IEF ratio (inverted)  5 %    [↓ = panic]
  6. Forex Risk-On/Off    – AUD/JPY (inverted)          5 %    [↓ = panic]
  7. Equity Beta Appetite – SPHB / SPLV ratio (inverted) 5 %   [↓ = panic]
  8. Growth Expectations  – Copper / Gold (inverted)    5 %    [↓ = panic]

  ── 0DTE Gamma Squeeze Multiplier ──
  9. VIX9D (^VIX9D) vs VIX – if VIX9D > VIX, composite × 1.25

Methodology:
  1. Fetch ~2 years of daily data (21-day rolling window is fast).
  2. Derive 8 component series.
  3. Compute rolling 21-day percentile rank for each (0–10 scale).
  4. Weighted composite: 60 % (VIX+HYG) + 20 % vol + 20 % sentiment.
  5. Non-linear stress amplification: excess above 7.0 scaled by 1.5×.
  6. 0DTE gamma squeeze: if VIX9D > VIX, composite × 1.25.
  7. 3-day SMA to keep jitter but remove broken-data spikes.
  8. Render Bloomberg-terminal-style chart with threshold at 9.22.
"""

import warnings
warnings.filterwarnings("ignore")

import datetime as dt
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
import yfinance as yf
import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as mticker


# ── 1. CONFIGURATION ────────────────────────────────────────────────────────

TICKERS = {
    "VIX":    "^VIX",
    "VIX9D":  "^VIX9D",     # 9-day VIX (0DTE gamma squeeze detection)
    "TLT":    "TLT",
    "SKEW":   "^SKEW",
    "HYG":    "HYG",
    "LQD":    "LQD",
    "IEF":    "IEF",
    "AUDJPY": "AUDJPY=X",
    "SPHB":   "SPHB",
    "SPLV":   "SPLV",
    "HG":     "HG=F",
    "GC":     "GC=F",
}

PCTILE_WINDOW  = 21         # 1-month rolling percentile (short-term sentiment)
TLT_VOL_WINDOW = 20         # 20-day rolling std-dev for MOVE proxy
SMA_SMOOTH     = 3          # 3-day SMA on final composite (keep jitter)
LOOKBACK_YEARS = 2          # fetch ~2 years (21-day window fills quickly)

# Display window
DISPLAY_START = "2025-02-06"
DISPLAY_END   = "2026-02-06"

# Stress threshold (matches Bloomberg image)
STRESS_LEVEL = 9.22

OUTPUT_FILE = "us_panic_index.png"

# ── Signal weights (must sum to 1.0) ──
# Forced-selling core:  VIX 30 % + HYG 30 %  = 60 %
# Supporting vol:       TLT_Vol 10 % + SKEW 10 %  = 20 %
# Macro / sentiment:    Credit, AUDJPY, EqBeta, Growth  = 5 % each = 20 %
WEIGHTS = {
    "VIX":     0.30,
    "HYG":     0.30,
    "TLT_Vol": 0.10,
    "SKEW":    0.10,
    "Credit":  0.05,
    "AUDJPY":  0.05,
    "EqBeta":  0.05,
    "Growth":  0.05,
}

# Non-linear stress amplification threshold (on 0-10 scale)
# Composite above this level has the excess multiplied by 1.5×
STRESS_KNEE = 7.0
STRESS_MULT = 1.5

# 0DTE Gamma squeeze: when VIX9D > VIX, short-dated vol is elevated
# relative to standard VIX → gamma squeeze risk → amplify panic by 1.25×
GAMMA_SQUEEZE_MULT = 1.25


# ── 2. DATA FETCHING ────────────────────────────────────────────────────────

def fetch_data() -> pd.DataFrame:
    """Download price data from Yahoo Finance and return a combined DataFrame."""
    end_date   = dt.date.today() + dt.timedelta(days=1)
    start_date = end_date - dt.timedelta(days=int(365.25 * LOOKBACK_YEARS) + 120)

    frames = {}
    for name, ticker in TICKERS.items():
        print(f"  Fetching {name:>6s} ({ticker}) …")
        try:
            df = yf.download(ticker, start=start_date, end=end_date,
                             progress=False, auto_adjust=True)
            if df.empty:
                print(f"    ⚠ No data for {ticker}")
                continue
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

def _rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    """
    Rolling percentile rank of the *last* value within the window.
    Returns a value between 0.0 and 10.0.
    Uses scipy.stats.percentileofscore (mean method) for accuracy.
    """
    min_obs = max(window // 2, 10)   # for a 21-day window: min 10 obs

    def _pctile(x):
        if np.isnan(x[-1]):
            return np.nan
        return sp_stats.percentileofscore(x, x[-1], kind="mean") / 10.0

    return series.rolling(window, min_periods=min_obs).apply(_pctile, raw=True)


def compute_panic_index(raw: pd.DataFrame) -> pd.Series:
    """
    Build the 8-factor Cross-Asset Panic Index using percentile ranking
    and stress-heavy weighting.

    Every component is scored 0–10 where 10 = maximum panic.
    """
    # Forward-fill raw prices so that cross-asset calendars align
    # (e.g. forex dates vs equity-only dates).  Standard practice for
    # multi-asset models – carry forward the last known close.
    raw = raw.ffill()

    scores = pd.DataFrame(index=raw.index)

    # ────────────────────────────────────────────────────────────────
    # VOLATILITY GROUP  (40 %)
    # ────────────────────────────────────────────────────────────────

    # VIX: higher value = more panic → rank normally
    if "VIX" in raw.columns:
        scores["VIX"] = _rolling_percentile(raw["VIX"], PCTILE_WINDOW)

    # TLT Vol proxy: higher = more panic → rank normally
    if "TLT" in raw.columns:
        tlt_ret = np.log(raw["TLT"] / raw["TLT"].shift(1))
        tlt_vol = tlt_ret.rolling(TLT_VOL_WINDOW).std() * np.sqrt(252)
        scores["TLT_Vol"] = _rolling_percentile(tlt_vol, PCTILE_WINDOW)

    # SKEW: higher = more tail risk → rank normally
    if "SKEW" in raw.columns:
        scores["SKEW"] = _rolling_percentile(raw["SKEW"], PCTILE_WINDOW)

    # ────────────────────────────────────────────────────────────────
    # CREDIT GROUP  (30 %)
    # ────────────────────────────────────────────────────────────────

    # HYG: lower price = wider spreads = panic → rank in REVERSE
    if "HYG" in raw.columns:
        scores["HYG"] = 10.0 - _rolling_percentile(raw["HYG"], PCTILE_WINDOW)

    # LQD/IEF credit ratio: lower = wider spreads = panic → REVERSE
    if "LQD" in raw.columns and "IEF" in raw.columns:
        credit_ratio = raw["LQD"] / raw["IEF"]
        scores["Credit"] = 10.0 - _rolling_percentile(credit_ratio, PCTILE_WINDOW)

    # ────────────────────────────────────────────────────────────────
    # RISK SENTIMENT GROUP  (30 %)
    # ────────────────────────────────────────────────────────────────

    # AUD/JPY: lower = risk-off = panic → REVERSE
    if "AUDJPY" in raw.columns:
        scores["AUDJPY"] = 10.0 - _rolling_percentile(raw["AUDJPY"], PCTILE_WINDOW)

    # SPHB/SPLV: lower = risk-off = panic → REVERSE
    if "SPHB" in raw.columns and "SPLV" in raw.columns:
        eq_ratio = raw["SPHB"] / raw["SPLV"]
        scores["EqBeta"] = 10.0 - _rolling_percentile(eq_ratio, PCTILE_WINDOW)

    # Copper/Gold: lower = weaker growth = panic → REVERSE
    if "HG" in raw.columns and "GC" in raw.columns:
        growth_ratio = raw["HG"] / raw["GC"]
        scores["Growth"] = 10.0 - _rolling_percentile(growth_ratio, PCTILE_WINDOW)

    n_signals = scores.shape[1]
    print(f"    Active signals: {n_signals}  ({', '.join(scores.columns)})")

    # ── Weighted composite (weighted nanmean per row) ──
    available_weights = {k: v for k, v in WEIGHTS.items() if k in scores.columns}
    w_total = sum(available_weights.values())
    norm_weights = {k: v / w_total for k, v in available_weights.items()}

    # Forward-fill individual signals, then compute weighted average
    # only over non-NaN entries per row (handles mismatched calendars).
    filled = scores.ffill()
    w_arr  = np.array([norm_weights[c] for c in filled.columns])
    vals   = filled.values                          # (T, 8)
    mask   = ~np.isnan(vals)                        # True where valid
    wt_sum = (mask * w_arr).sum(axis=1)             # actual weight per row
    wt_sum[wt_sum == 0] = np.nan
    composite = pd.Series(
        np.nansum(vals * w_arr, axis=1) / wt_sum,
        index=filled.index,
    )

    print(f"    Weights (normalised): "
          + "  ".join(f"{k}={v:.1%}" for k, v in norm_weights.items()))

    # ── 3-day SMA to keep jitter but remove broken-data spikes ──
    composite = composite.rolling(SMA_SMOOTH, min_periods=1).mean()

    # ── Non-linear stress amplification ──
    # Anything above STRESS_KNEE (7.0) has its excess multiplied by 1.5×,
    # making the line "launch" toward 9.22 faster during stress events.
    excess = (composite - STRESS_KNEE).clip(lower=0)
    composite = composite + excess * (STRESS_MULT - 1.0)

    # ── 0DTE Gamma Squeeze multiplier ──
    # When VIX9D > VIX, short-dated implied vol exceeds standard 30-day
    # VIX → elevated 0DTE gamma risk → amplify the panic score by 1.25×.
    if "VIX" in raw.columns and "VIX9D" in raw.columns:
        vix   = raw["VIX"]
        vix9d = raw["VIX9D"]
        gamma_squeeze = (vix9d > vix).astype(float)
        # Multiplier: 1.0 on normal days, GAMMA_SQUEEZE_MULT on squeeze days
        multiplier = 1.0 + gamma_squeeze * (GAMMA_SQUEEZE_MULT - 1.0)
        composite = composite * multiplier
        n_squeeze = int(gamma_squeeze.loc[
            gamma_squeeze.index >= pd.Timestamp(DISPLAY_START)].sum())
        print(f"    0DTE gamma squeeze days (display window): {n_squeeze}")
    else:
        print("    0DTE gamma squeeze: VIX9D not available — skipped")

    composite = composite.clip(0, 10)

    composite.name = "US Panic Index"
    return composite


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

    # ── Summary statistics from the VISIBLE range only ──
    stat_high = series.max()
    stat_low  = series.min()
    stat_avg  = series.mean()
    stat_last = series.iloc[-1]
    stat_std  = series.std()

    # 1-day change
    stat_chg = (series.iloc[-1] - series.iloc[-2]) if len(series) >= 2 else 0.0

    # ── Figure setup ──
    fig, ax = plt.subplots(figsize=(14, 7.5), facecolor="#000000")
    ax.set_facecolor("#000000")

    # ── Main panic line: 1.5pt white, zorder above grid ──
    ax.plot(series.index, series.values,
            color="#FFFFFF", linewidth=1.5, solid_capstyle="round", zorder=5)

    # ── Red stress threshold at 9.22 ──
    ax.axhline(y=STRESS_LEVEL, color="#FF0000", linewidth=1.2,
               linestyle="-", zorder=3)

    # ── Grid: faint dotted grey ──
    ax.grid(True, which="major", color="#333333", linewidth=0.5,
            linestyle=":", zorder=1)

    # ── Y-axis: right side, integer ticks 1–10 ──
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.set_ylim(0.5, 10.5)
    ax.yaxis.set_major_locator(mticker.FixedLocator(
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))
    ax.tick_params(axis="y", colors="#CCCCCC", labelsize=9, direction="in")

    # ── X-axis: monthly labels ──
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.tick_params(axis="x", colors="#CCCCCC", labelsize=9)
    ax.tick_params(axis="both", length=0)

    # Spine colours
    for spine in ax.spines.values():
        spine.set_color("#444444")

    # ── Title ──
    ax.set_title("Panic Index", fontsize=14, color="#CCCCCC",
                 fontfamily="sans-serif", fontweight="normal", pad=20)

    # ── Sentiment label (top-left inside axes, at 0.02, 0.95) ──
    if stat_last > 8.0:
        sentiment_text, sentiment_color = "EXTREME PANIC", "#FF0000"
    elif stat_last < 2.0:
        sentiment_text, sentiment_color = "EUPHORIA / GREED", "#00FF00"
    else:
        sentiment_text, sentiment_color = "NEUTRAL / STABLE", "#FFFFFF"

    ax.text(0.02, 0.95, sentiment_text,
            transform=ax.transAxes, fontsize=12, fontweight="bold",
            color=sentiment_color, fontfamily="monospace",
            va="top", ha="left", zorder=10)

    # ── Date range labels ──
    d0 = series.index[0].strftime("%-d%b%Y")
    d1 = series.index[-1].strftime("%-d%b%Y")
    fig.text(0.09, 0.945, f"\u251C-{d0}\u2014",
             fontsize=9, color="#CCCCCC", fontfamily="monospace",
             ha="left", va="top")
    fig.text(0.91, 0.945, f"\u2014{d1}-\u2524",
             fontsize=9, color="#CCCCCC", fontfamily="monospace",
             ha="right", va="top")

    # ── Footer: legend + sentiment + stats ──
    footer_base = 0.065
    row_gap     = 0.025
    lx          = 0.06

    # Legend swatch + name + sentiment label
    fig.text(lx, footer_base, "\u2014",
             fontsize=12, color="#FFFFFF", fontfamily="monospace",
             ha="left", va="center", fontweight="bold")
    fig.text(lx + 0.018, footer_base,
             f" US Panic Index  {stat_last:.2f}",
             fontsize=9, color="#CCCCCC", fontfamily="monospace",
             ha="left", va="center", fontweight="bold")
    # Sentiment tag right after the value in the legend area
    fig.text(lx + 0.018, footer_base - row_gap,
             f" {sentiment_text}",
             fontsize=8, color=sentiment_color, fontfamily="monospace",
             ha="left", va="center", fontweight="bold")

    # Column headers
    hx0     = 0.38
    headers = ["High", "Low", "Avg.", "Last", "StdDev"]
    hsp     = 0.115
    for i, h in enumerate(headers):
        fig.text(hx0 + i * hsp, footer_base, h,
                 fontsize=9, color="#CCCCCC", fontfamily="monospace",
                 ha="center", va="center")

    # Column values
    chg_sign = "+" if stat_chg >= 0 else ""
    last_str = f"{stat_last:.2f} ({chg_sign}{stat_chg:.2f})"

    values = [f"{stat_high:.2f}", f"{stat_low:.2f}", f"{stat_avg:.1f}",
              last_str, f"{stat_std:.1f}"]
    colors = ["#CCCCCC"] * 5
    # "Last" column always bold; turn red if > 9.0
    last_color = "#FF0000" if stat_last > 9.0 else "#CCCCCC"
    colors[3] = last_color

    for i, (v, c) in enumerate(zip(values, colors)):
        is_last = (i == 3)
        fig.text(hx0 + i * hsp, footer_base - row_gap, v,
                 fontsize=9, color=c, fontfamily="monospace",
                 ha="center", va="center",
                 fontweight="bold" if is_last else "normal")

    plt.subplots_adjust(left=0.05, right=0.94, top=0.90, bottom=0.14)
    fig.savefig(output, dpi=180, facecolor="#000000", bbox_inches="tight")
    plt.close(fig)
    print(f"\n✓ Chart saved → {output}")


# ── 5. MAIN ─────────────────────────────────────────────────────────────────

def main():
    print("US Panic Index Dashboard  ·  Short-Term Sentiment")
    print("=" * 52)

    print("\n[1/3] Downloading market data …")
    raw = fetch_data()

    print(f"\n[2/3] Computing Panic Index ({len(raw)} trading days) …")
    panic = compute_panic_index(raw)

    print(f"\n[3/3] Rendering Bloomberg-style chart …")
    render_chart(panic)


if __name__ == "__main__":
    main()
