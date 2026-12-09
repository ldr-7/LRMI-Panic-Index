"""Shared Panic Index construction used by the research scripts.

All functions take a wide DataFrame of closes indexed by date with columns VIX, TLT, HYG, SKEW (+ any others).
"""
import pathlib
import numpy as np
import pandas as pd

DATA = pathlib.Path(__file__).resolve().parent / "data"
NAMES = {"^VIX": "VIX", "TLT": "TLT", "HYG": "HYG", "^SKEW": "SKEW", "SPY": "SPY", "QQQ": "QQQ", "IWM": "IWM"}
COMPONENTS = ["VIX", "MOVE", "HYG", "SKEW"]
Z_WINDOW, Z_MIN, TLT_VOL_WINDOW, CLIP = 252, 60, 20, 3.0


def load_snapshot(name: str = "prices_20261208.csv", field: str = "adj_close") -> pd.DataFrame:
    raw = pd.read_csv(DATA / name, parse_dates=["date"])
    wide = raw.pivot(index="date", columns="ticker", values=field).rename(columns=NAMES)
    return wide.sort_index()


def components(px: pd.DataFrame) -> pd.DataFrame:
    """Stress-oriented raw components (higher = more stress)."""
    return pd.DataFrame({
        "VIX": px["VIX"],
        "MOVE": np.log(px["TLT"] / px["TLT"].shift()).rolling(TLT_VOL_WINDOW).std() * np.sqrt(252),
        "HYG": -px["HYG"],
        "SKEW": px["SKEW"],
    })


def zscores(comp: pd.DataFrame) -> pd.DataFrame:
    m = comp.rolling(Z_WINDOW, min_periods=Z_MIN).mean()
    s = comp.rolling(Z_WINDOW, min_periods=Z_MIN).std()
    return ((comp - m) / s).clip(-CLIP, CLIP)


def composite(px: pd.DataFrame, cols=COMPONENTS) -> pd.Series:
    """Equal-weight mean of available clipped z-scores (pandas skipna, as in us_panic_index.py)."""
    return zscores(components(px))[list(cols)].mean(axis=1)


def pit_percentile(c: pd.Series, min_periods: int = 252) -> pd.Series:
    """Expanding-window percentile rank of today's value among all values to date (inclusive)."""
    return c.dropna().expanding(min_periods=min_periods).rank(pct=True)


def minmax(c: pd.Series, start, end) -> pd.Series:
    """Display scaling used by the charts: 0-10 over [start, end]. Uses the whole window, so not point-in-time."""
    w = c.loc[start:end].dropna()
    return (10 * (c - w.min()) / (w.max() - w.min())).clip(0, 10)
