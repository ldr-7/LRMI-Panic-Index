#!/usr/bin/env python3
"""
US Panic Index Dashboard
========================
A composite market stress indicator displayed in a Bloomberg Terminal aesthetic.

Components (equally weighted, see panic_core.py for the frozen specification):
  1. Equity Volatility    – Cboe VIX (official Cboe history)
  2. Treasury Volatility  – 20-session realized vol of TLT returns (MOVE proxy)
  3. Credit Stress        – Inverted HYG dividend-adjusted price Z-score
  4. Equity Tail Risk     – Cboe SKEW (official Cboe history)

The plotted value is the expanding percentile of the composite: on each day, the share of all
prior valid days (since 2008) with a lower or equal composite. It uses only data available that day.
Days on which any input is missing are left blank rather than averaged from a partial set.
"""
import argparse
import datetime as dt
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

import panic_core as pc

HISTORY_START = pc.SPEC["history_start"]
STRESS_PERCENTILE = 90.0
OUTPUT_FILE = "us_panic_index.png"


def render_chart(frame: pd.DataFrame, start, end, output: str = OUTPUT_FILE):
    window = frame.loc[start:end]
    series = window["percentile"] * 100
    valid = series.dropna()
    if valid.empty:
        print("No data in the display window — chart not generated.")
        return

    stat_high, stat_low, stat_avg, stat_last = valid.max(), valid.min(), valid.mean(), valid.iloc[-1]
    n_missing = int(window["missing_input"].sum())

    fig, ax = plt.subplots(figsize=(14, 7.5), facecolor="#000000")
    ax.set_facecolor("#000000")
    ax.plot(series.index, series.values, color="#FFFFFF", linewidth=1.5, solid_capstyle="round")
    ax.axhline(y=STRESS_PERCENTILE, color="#FF0000", linewidth=1.0, linestyle="-")
    for d in window.index[window["missing_input"]]:
        ax.axvline(d, color="#555555", linewidth=0.8, linestyle=":")

    ax.grid(True, which="major", color="#333333", linewidth=0.5, linestyle=":")
    ax.yaxis.set_label_position("right")
    ax.yaxis.tick_right()
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(10))
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f"))
    ax.tick_params(axis="y", colors="#CCCCCC", labelsize=9, direction="in")
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.tick_params(axis="x", colors="#CCCCCC", labelsize=9)
    ax.tick_params(axis="both", length=0)
    for spine in ax.spines.values():
        spine.set_color("#444444")

    ax.set_title("Panic Index (percentile vs. history since 2008)", fontsize=14, color="#CCCCCC",
                 fontfamily="sans-serif", fontweight="normal", pad=20)
    fig.text(0.09, 0.945, f"\u251C-{valid.index[0].strftime('%-d%b%Y')}\u2014",
             fontsize=9, color="#CCCCCC", fontfamily="monospace", ha="left", va="top")
    fig.text(0.91, 0.945, f"\u2014{valid.index[-1].strftime('%-d%b%Y')}-\u2524",
             fontsize=9, color="#CCCCCC", fontfamily="monospace", ha="right", va="top")

    footer_base, row_gap, lx = 0.065, 0.025, 0.10
    fig.text(lx, footer_base, "\u2014", fontsize=12, color="#FFFFFF", fontfamily="monospace",
             ha="left", va="center", fontweight="bold")
    fig.text(lx + 0.02, footer_base, f" US Panic Index  {stat_last:.1f}th pct",
             fontsize=9, color="#CCCCCC", fontfamily="monospace", ha="left", va="center")
    if n_missing:
        fig.text(lx + 0.02, footer_base - row_gap, f" {n_missing} session(s) missing input (dotted)",
                 fontsize=8, color="#888888", fontfamily="monospace", ha="left", va="center")
    headers = ["High", "Low", "Avg.", "Last", "Composite"]
    values = [f"{stat_high:.1f}", f"{stat_low:.1f}", f"{stat_avg:.1f}", f"{stat_last:.1f}",
              f"{window['composite'].dropna().iloc[-1]:+.2f}"]
    for i, (hdr, v) in enumerate(zip(headers, values)):
        x = 0.40 + i * 0.105
        fig.text(x, footer_base, hdr, fontsize=9, color="#CCCCCC", fontfamily="monospace", ha="center", va="center")
        fig.text(x, footer_base - row_gap, v, fontsize=9, color="#CCCCCC", fontfamily="monospace", ha="center", va="center")

    plt.subplots_adjust(left=0.05, right=0.94, top=0.90, bottom=0.14)
    fig.savefig(output, dpi=180, facecolor="#000000", bbox_inches="tight")
    plt.close(fig)
    print(f"\n✓ Chart saved → {output}")


def main():
    today = dt.date.today()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--end", default=today.isoformat(), help="last date shown (default: today)")
    ap.add_argument("--days", type=int, default=365, help="calendar days shown (default: 365)")
    ap.add_argument("--output", default=OUTPUT_FILE)
    args = ap.parse_args()
    end = pd.Timestamp(args.end)
    start = end - pd.Timedelta(days=args.days)

    print("US Panic Index Dashboard")
    print("=" * 40)
    print("\n[1/3] Downloading market data (Cboe VIX/SKEW, Yahoo adjusted TLT/HYG) …")
    raw = pc.fetch_live(HISTORY_START, end + pd.Timedelta(days=1))

    print("\n[2/3] Computing Panic Index …")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", pc.PanicDataWarning)
        frame, _ = pc.build(raw)
    for w in caught:
        print(f"  ⚠ {w.message}")
    last = frame.dropna(subset=["percentile"]).iloc[-1]
    print(f"  Last valid session {last.name.date()}: composite {last.composite:+.3f}, percentile {last.percentile * 100:.1f}")

    print("\n[3/3] Rendering Bloomberg-style chart …")
    render_chart(frame, start, end, args.output)


if __name__ == "__main__":
    main()
