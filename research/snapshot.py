#!/usr/bin/env python3
"""Download a frozen daily price snapshot so every research script runs on identical data.

Writes research/data/prices_<YYYYMMDD>.csv (long format, unadjusted OHLC plus adjusted close)
and a sidecar JSON with download metadata.
"""
import argparse, datetime as dt, json, pathlib
import pandas as pd, yfinance as yf

TICKERS = ["^VIX", "TLT", "HYG", "^SKEW", "SPY", "QQQ", "IWM"]
DATA = pathlib.Path(__file__).resolve().parent / "data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2006-01-01")
    ap.add_argument("--tickers", nargs="*", default=TICKERS)
    ap.add_argument("--prefix", default="prices", help="output file prefix")
    args = ap.parse_args()

    frames = []
    for t in args.tickers:
        df = yf.download(t, start=args.start, auto_adjust=False, actions=False, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.rename(columns=str.lower).rename(columns={"adj close": "adj_close"})
        df.index.name = "date"
        df["ticker"] = t
        frames.append(df.reset_index()[["date", "ticker", "open", "high", "low", "close", "adj_close", "volume"]])
    out = pd.concat(frames).sort_values(["ticker", "date"])

    last = out.date.max().strftime("%Y%m%d")
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{args.prefix}_{last}.csv"
    out.to_csv(path, index=False, float_format="%.6f")
    meta = dict(downloaded_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), source="Yahoo Finance via yfinance",
                yfinance_version=yf.__version__, start=args.start, last_date=str(out.date.max().date()),
                rows={t: int((out.ticker == t).sum()) for t in args.tickers})
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(path, json.dumps(meta))


if __name__ == "__main__":
    main()
