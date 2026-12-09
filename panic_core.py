"""
Panic Index core — frozen primary specification.

Inputs (all closes on NYSE sessions):
  VIX   Cboe official VIX close                      higher = more stress
  MOVE  20-session realized vol of TLT log returns    higher = more stress   (TLT dividend-adjusted)
  HYG   negative HYG dividend-adjusted close          higher = more stress
  SKEW  Cboe official SKEW                            higher = more stress

Each input -> 252-session rolling z-score (min 60 obs), clipped to +/-3.
Composite = equal-weight mean of the four z-scores, only on sessions where all four exist.
Displayed index = expanding percentile rank of the composite (min 252 valid obs), using data to date only.
"""
from __future__ import annotations

import io
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SPEC = {
    # First date of input history; changing it changes early z-scores and therefore every later percentile.
    "history_start": "2006-01-03",
    "components": ("VIX", "MOVE", "HYG", "SKEW"),
    "z_window": 252,
    "z_min_periods": 60,
    "clip": 3.0,
    "tlt_vol_window": 20,
    # A single missing TLT close removes two daily returns; 18 of 20 keeps bond vol alive through it.
    "tlt_vol_min_obs": 18,
    "pct_min_periods": 252,
}
RAW_INPUTS = ("VIX", "TLT", "HYG", "SKEW")
CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv"


class PanicDataWarning(UserWarning):
    pass


def nyse_sessions(start, end) -> pd.DatetimeIndex:
    import pandas_market_calendars as mcal
    days = mcal.get_calendar("NYSE").valid_days(start_date=start, end_date=end)
    return pd.DatetimeIndex(days.tz_localize(None).normalize(), name="date")


@dataclass
class AlignReport:
    off_session_rows: dict = field(default_factory=dict)     # input -> list of dropped dates
    missing_sessions: dict = field(default_factory=dict)     # input -> list of sessions with no value
    bond_vol_blank: list = field(default_factory=list)       # sessions where bond vol is NaN after warm-up

    def messages(self) -> list[str]:
        out = []
        for k, v in self.off_session_rows.items():
            if v:
                out.append(f"{k}: dropped {len(v)} row(s) outside NYSE sessions: {', '.join(d.strftime('%Y-%m-%d') for d in v[-5:])}")
        for k, v in self.missing_sessions.items():
            if v:
                out.append(f"{k}: missing on {len(v)} NYSE session(s); those sessions are flagged missing: "
                           f"{', '.join(d.strftime('%Y-%m-%d') for d in v[-5:])}")
        if self.bond_vol_blank:
            out.append(f"Bond vol (TLT realized vol) blank on {len(self.bond_vol_blank)} session(s) after warm-up "
                       f"(more than {SPEC['tlt_vol_window'] - SPEC['tlt_vol_min_obs']} missing returns in a window): "
                       f"{', '.join(d.strftime('%Y-%m-%d') for d in self.bond_vol_blank[-5:])}")
        return out


def align_to_sessions(raw: pd.DataFrame, sessions: pd.DatetimeIndex) -> tuple[pd.DataFrame, AlignReport]:
    """Put every input on the NYSE session calendar. Off-session prints are dropped, gaps stay NaN (never filled)."""
    rep = AlignReport()
    raw = raw.copy()
    raw.index = pd.DatetimeIndex(raw.index).tz_localize(None).normalize()
    inside = raw.index[(raw.index >= sessions[0]) & (raw.index <= sessions[-1])]
    for col in raw.columns:
        s = raw.loc[inside, col].dropna()
        rep.off_session_rows[col] = list(s.index.difference(sessions))
        first = s.index.min() if len(s) else None
        if first is not None:
            have = s.index.intersection(sessions)
            rep.missing_sessions[col] = list(sessions[sessions >= first].difference(have))
    return raw.reindex(sessions), rep


def components(px: pd.DataFrame, spec: dict = SPEC) -> pd.DataFrame:
    tlt_ret = np.log(px["TLT"] / px["TLT"].shift())
    move = tlt_ret.rolling(spec["tlt_vol_window"], min_periods=spec["tlt_vol_min_obs"]).std() * np.sqrt(252)
    return pd.DataFrame({"VIX": px["VIX"], "MOVE": move, "HYG": -px["HYG"], "SKEW": px["SKEW"]}, index=px.index)


def zscores(comp: pd.DataFrame, spec: dict = SPEC) -> pd.DataFrame:
    roll = comp.rolling(spec["z_window"], min_periods=spec["z_min_periods"])
    return ((comp - roll.mean()) / roll.std()).clip(-spec["clip"], spec["clip"])


def composite(z: pd.DataFrame, cols=None) -> pd.Series:
    cols = list(cols or SPEC["components"])
    zz = z[cols]
    return zz.mean(axis=1).where(zz.notna().all(axis=1))


def pit_percentile(c: pd.Series, min_periods: int = SPEC["pct_min_periods"]) -> pd.Series:
    """Expanding percentile rank in (0, 1] of each valid value among all valid values up to and including that day."""
    valid = c.dropna()
    return valid.expanding(min_periods=min_periods).rank(pct=True).reindex(c.index)


def build(raw: pd.DataFrame, sessions: pd.DatetimeIndex | None = None, spec: dict = SPEC, cols=None,
          warn: bool = True) -> tuple[pd.DataFrame, AlignReport]:
    """raw: columns VIX, TLT, HYG, SKEW (any date index). Returns per-session frame and data report."""
    raw = raw[list(RAW_INPUTS)]
    if sessions is None:
        idx = pd.DatetimeIndex(raw.dropna(how="all").index)
        sessions = nyse_sessions(idx.min(), idx.max())
    px, rep = align_to_sessions(raw, sessions)
    comp = components(px, spec)
    z = zscores(comp, spec)
    c = composite(z, cols)

    tlt_live = px["TLT"].notna().cumsum() > spec["tlt_vol_window"]
    rep.bond_vol_blank = list(comp.index[tlt_live & comp["MOVE"].isna() & px["TLT"].notna()])
    raw_missing = px.isna().any(axis=1) & (px.notna().cumsum() > 0).all(axis=1)

    out = pd.concat([px, comp.add_prefix("comp_"), z.add_prefix("z_")], axis=1)
    out["missing_input"] = raw_missing
    out["composite"] = c.where(~raw_missing)
    out["percentile"] = pit_percentile(out["composite"], spec["pct_min_periods"])
    if warn:
        for m in rep.messages():
            warnings.warn(m, PanicDataWarning, stacklevel=2)
    return out, rep


# ---------------------------------------------------------------- data loading

def parse_cboe_csv(text: str, name: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().upper() for c in df.columns]
    col = "CLOSE" if "CLOSE" in df.columns else name.upper()
    s = pd.Series(df[col].astype(float).values, index=pd.to_datetime(df["DATE"], format="%m/%d/%Y"), name=name)
    return s.sort_index()


def fetch_cboe(name: str, timeout: int = 30) -> pd.Series:
    import requests
    r = requests.get(CBOE_URL.format(name=name), headers={"User-Agent": "Mozilla/5.0"}, timeout=timeout)
    r.raise_for_status()
    return parse_cboe_csv(r.text, name)


def fetch_etf_adjusted(ticker: str, start, end) -> pd.Series:
    """Dividend- and split-adjusted closes (yfinance auto_adjust=True)."""
    import yfinance as yf
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, actions=False, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"].squeeze().rename(ticker)


def fetch_live(start, end) -> pd.DataFrame:
    return pd.concat({
        "VIX": fetch_cboe("VIX"),
        "TLT": fetch_etf_adjusted("TLT", start, end),
        "HYG": fetch_etf_adjusted("HYG", start, end),
        "SKEW": fetch_cboe("SKEW"),
    }, axis=1, sort=True).loc[pd.Timestamp(start):pd.Timestamp(end)]
