#!/usr/bin/env python3
"""Phase 1 data audit of the Panic Index. Runs entirely on the frozen snapshot.

Writes research/phase1_audit_output.txt.
"""
import io, sys, contextlib
import numpy as np
import pandas as pd
import panic_lib as pl

buf = io.StringIO()
out = contextlib.redirect_stdout(buf)
out.__enter__()

raw = pl.load_snapshot()                       # outer-joined adjusted closes
unadj = pl.load_snapshot(field="close")
vol = pl.load_snapshot(field="volume")
idx_cols = ["VIX", "TLT", "HYG", "SKEW"]
ASOF = pd.Timestamp("2026-12-08")
Y1 = (ASOF - pd.Timedelta(days=365))


def h(t): print(f"\n## {t}\n")


# ---------------------------------------------------------------- 1. calendar / coverage
h("1. Calendar coverage (outer join of all tickers, adjusted closes)")
common = raw[["SPY", "QQQ", "IWM", "TLT"]].dropna().index
print("Snapshot range:", raw.index.min().date(), "to", raw.index.max().date())
print("First valid date per ticker:", {c: str(raw[c].first_valid_index().date()) for c in raw})
extra = raw.index.difference(common)
print(f"Rows not on the ETF trading calendar: {len(extra)}")
for d in extra:
    print("  ", d.date(), d.day_name(), {c: (None if pd.isna(raw.at[d, c]) else round(raw.at[d, c], 2)) for c in raw})
sk = raw.loc[common, "SKEW"]
miss_skew = sk[sk.index >= sk.first_valid_index()].isna()
print(f"ETF trading days with SKEW missing (after SKEW start): {int(miss_skew.sum())}")
print("  by year:", miss_skew[miss_skew].groupby(miss_skew[miss_skew].index.year).size().to_dict())
for c in ["VIX", "SKEW", "HYG", "TLT"]:
    s = raw.loc[common, c].dropna()
    rep = (s.diff() == 0)
    run_id = (~rep).cumsum()
    runs3 = rep.groupby(run_id).sum()
    print(f"{c}: identical consecutive closes = {int(rep.sum())}; runs of 3+ identical closes = {int((runs3 >= 2).sum())}")

h("1b. Yahoo vs Cboe official history (VIX close, SKEW)")
cb_vix = pd.read_csv(pl.DATA / "cboe_VIX_History_20261208.csv", parse_dates=["DATE"]).set_index("DATE")["CLOSE"]
cb_skew = pd.read_csv(pl.DATA / "cboe_SKEW_History_20261208.csv", parse_dates=["DATE"]).set_index("DATE")["SKEW"]
for name, yh, cb in [("VIX", raw["VIX"], cb_vix), ("SKEW", raw["SKEW"], cb_skew)]:
    yh = yh.loc["2006-01-03":].dropna(); cb = cb.loc["2006-01-03":"2026-12-08"].dropna()
    both = yh.index.intersection(cb.index)
    diff = (yh.loc[both] - cb.loc[both]).abs()
    only_cb = cb.index.difference(yh.index).intersection(common)
    print(f"{name}: Yahoo rows {len(yh)}, Cboe rows {len(cb)}, common {len(both)}, |diff|>0.011 on {int((diff > 0.011).sum())} days"
          f" (max {diff.max():.2f}); on ETF days present at Cboe but missing at Yahoo: {len(only_cb)}")
    if (diff > 0.011).any():
        print("   largest mismatches:", {str(k.date()): (round(yh[k], 2), round(cb[k], 2)) for k in diff.nlargest(5).index})
    print(f"   Cboe rows on non-ETF days 2026: {[str(d.date()) for d in cb.loc['2026'].index.difference(common)]}")
    rep = (cb.loc[both].diff() == 0); print(f"   Cboe identical consecutive values: {int(rep.sum())}")
etf_days = raw[["SPY", "TLT"]].dropna().index
yk, ck = raw["SKEW"].reindex(etf_days), cb_skew.reindex(etf_days)
bad = (yk - ck).abs() > 0.011
lag1 = bad & ((yk - ck.shift(1)).abs() <= 0.011)
print(f"SKEW mismatches where Yahoo(t) == Cboe(t-1), i.e. Yahoo stale by one day: {int(lag1.sum())} of {int(bad.sum())};"
      f" by year {lag1[lag1].groupby(lag1[lag1].index.year).size().to_dict()}")

h("1c. Impact of replacing Yahoo VIX/SKEW with Cboe official values")
off = raw.loc[etf_days].copy()
off["VIX"], off["SKEW"] = cb_vix.reindex(etf_days), cb_skew.reindex(etf_days)
bt_y = raw[idx_cols + ["SPY", "QQQ", "IWM"]].dropna()
bt_o = off[idx_cols + ["SPY", "QQQ", "IWM"]].dropna()
cy, co = pl.composite(bt_y), pl.composite(bt_o)
py, po = pl.pit_percentile(cy), pl.pit_percentile(co)
j = pd.concat([py.rename("y"), po.rename("o")], axis=1, sort=True).dropna()
print(f"Rows: Yahoo inner join {len(bt_y)}, Cboe inner join {len(bt_o)}")
print(f"corr(C_yahoo, C_cboe) = {cy.corr(co):.4f}; max |dC| = {(cy - co).abs().max():.3f}")
print(f"Top-decile (pct>=0.90) days: Yahoo {int((j.y >= .9).sum())}, Cboe {int((j.o >= .9).sum())}, disagree on {int(((j.y >= .9) != (j.o >= .9)).sum())}")
print(f"Today: C_yahoo {cy.iloc[-1]:.3f} pct {py.iloc[-1]:.4f} | C_cboe {co.iloc[-1]:.3f} pct {po.iloc[-1]:.4f}")
z_o = pl.zscores(pl.components(bt_o)).iloc[-1].round(2).to_dict()
print("Today's component z (Cboe inputs):", z_o)
print("FRED BAMLH0A0HYM2 (ICE BofA US HY OAS) in snapshot starts",
      pd.read_csv(pl.DATA / "fred_BAMLH0A0HYM2_20261208.csv").iloc[0, 0], "(FRED serves only ~3 years of ICE data).")

# ---------------------------------------------------------------- 2. the 10.00 print
h("2. The 10.00 print on 2026-11-26")
d = pd.Timestamp("2026-11-26")
print("Thanksgiving 2026 = Thursday", d.date(), "(NYSE and Cboe closed).")
print("Snapshot row:", {c: (None if pd.isna(raw.at[d, c]) else round(raw.at[d, c], 2)) for c in raw})
print("VIX OHLC/volume that day:", unadj.loc[d - pd.Timedelta(days=2):d + pd.Timedelta(days=1), "VIX"].round(2).to_dict(),
      "| volume:", vol.at[d, "VIX"])
comp = pl.components(raw)
z = pl.zscores(comp)
c_orig = z.mean(axis=1)
win = slice("2026-11-20", "2026-12-08")
tab = z.loc[win].round(2).assign(n_components=z.loc[win].notna().sum(axis=1), composite=c_orig.loc[win].round(3))
print("\nOriginal-script z-scores (outer join, pandas skipna mean):")
print(tab.to_string())
print("\nMOVE proxy is NaN from 11-26 onward because log(TLT_t/TLT_t-1) is NaN on 11-26 and on 11-27,"
      " and rolling(20).std() returns NaN while any NaN is inside the window. It recovers on the 21st valid row after 11-27.")
mv = comp["MOVE"].loc["2026-11-26":].dropna()
print("First non-NaN MOVE after 11-26 in snapshot:", None if mv.empty else mv.index[0].date())

h("2b. Same defect on the other 2026 holiday rows (original script)")
for dd_ in ["2026-05-25", "2026-09-07"]:
    t = pd.Timestamp(dd_)
    print(f"  {dd_}: components available = {int(z.loc[t].notna().sum())}, composite = {c_orig.loc[t]:.3f}"
          f" vs prior day {c_orig.shift().loc[t]:.3f}; MOVE NaN for the next {int(comp['MOVE'].loc[t:].isna().cumprod().sum())} rows")

h("2c. Row-dropping in the backtest (inner join)")
keep3 = raw.loc[common, idx_cols]
c_keep = pl.composite(keep3)
c_drop = pl.composite(keep3.dropna())
dropped = keep3.index.difference(keep3.dropna().index)
print(f"ETF days dropped by the inner join since HYG start: {len(dropped.intersection(keep3.loc['2007-04-11':].index))} (SKEW gaps)")
dd = (c_keep.reindex(c_drop.index) - c_drop).abs().dropna()
print(f"|C(keep rows, skip missing SKEW) - C(drop rows)| on shared days: mean {dd.mean():.4f}, max {dd.max():.4f}")

# ---------------------------------------------------------------- 3. reconcile charts
h("3. Reconciling 6.04 vs 9.00 vs 6.53")
s_orig_1y = pl.minmax(c_orig, Y1, ASOF)
clean = raw[idx_cols].dropna()
c_clean = pl.composite(clean)
s_clean_1y = pl.minmax(c_clean, Y1, ASOF)
c_full = c_clean.loc["2007-10-29":]
s_clean_full = pl.minmax(c_full, c_full.dropna().index[0], ASOF)
bt = raw[idx_cols + ["SPY", "QQQ", "IWM"]].dropna()
c_bt = pl.composite(bt)
pct_bt = pl.pit_percentile(c_bt)
rows = []
for name, s, note in [
    ("A. Chart 1 as shipped", s_orig_1y, "outer join, holiday row kept, 1y min-max"),
    ("B. 1y, holiday rows dropped", s_clean_1y, "inner join of 4 inputs, 1y min-max"),
    ("C. Chart 2 full history", s_clean_full, "inner join of 4 inputs, min-max 2007-10-29..2026-12-08"),
]:
    w = s.loc[Y1:ASOF].dropna()
    oct_ = w.loc["2026-10-01":"2026-10-31"]
    rows.append([name, round(w.iloc[-1], 2), f"{w.idxmax().date()} = {w.max():.2f}", f"{oct_.idxmax().date()} = {oct_.max():.2f}", note])
print(pd.DataFrame(rows, columns=["Series", "2026-12-08", "Window max", "October max", "Construction"]).to_string(index=False))
print(f"\nBacktest/percentile series: raw composite C (mean of clipped z, no min-max) on the inner join of"
      f" VIX/TLT/HYG/SKEW/SPY/QQQ/IWM. C today = {c_bt.iloc[-1]:.3f}, PIT percentile = {pct_bt.iloc[-1]:.4f}.")
print("Min-max scaling appears only in charts and the '6.53' headline. It is never an input to any test.")
print(f"Max abs diff, C(inner join 4 inputs) vs C(backtest 7-ticker join) over common dates:"
      f" {(c_clean - c_bt).abs().dropna().max():.2e}")

# ---------------------------------------------------------------- 4. look-ahead: truncation test
h("4. Look-ahead audit: truncation test")
print("For 60 random dates d, rebuild each series using only rows <= d and compare its value at d with the full-sample value.")
rng = np.random.default_rng(0)
dates = sorted(rng.choice(pct_bt.index[300:], 60, replace=False))
res = {k: [] for k in ["composite C", "PIT percentile", "z VIX", "z MOVE", "z HYG", "z SKEW", "min-max (full window)", "min-max (1y window ending d+180)"]}
z_bt = pl.zscores(pl.components(bt))
for d in dates:
    sub = bt.loc[:d]
    zc = pl.zscores(pl.components(sub)); cc = zc.mean(axis=1); pc = pl.pit_percentile(cc)
    res["composite C"].append(abs(cc.iloc[-1] - c_bt.loc[d]))
    res["PIT percentile"].append(abs(pc.iloc[-1] - pct_bt.loc[d]))
    for k in pl.COMPONENTS:
        res[f"z {k}"].append(abs(zc[k].iloc[-1] - z_bt.at[d, k]))
    full_mm = pl.minmax(c_bt, c_bt.dropna().index[0], ASOF)
    pit_mm = pl.minmax(cc, cc.dropna().index[0], d)
    res["min-max (full window)"].append(abs(full_mm.loc[d] - pit_mm.iloc[-1]))
    e = min(d + pd.Timedelta(days=180), ASOF)
    res["min-max (1y window ending d+180)"].append(abs(pl.minmax(c_bt, e - pd.Timedelta(days=365), e).loc[d] - pl.minmax(cc, d - pd.Timedelta(days=365), d).iloc[-1]))
print(pd.DataFrame({k: [np.max(v), np.mean(v), int(np.sum(np.array(v) > 1e-9))] for k, v in res.items()},
                   index=["max abs diff", "mean abs diff", "dates differing (of 60)"]).T.to_string())

print("\nConcrete example of min-max look-ahead: the 2025-04-08 reading under different scaling windows")
for lab, s0, e in [("1y ending 2025-04-08 (what a reader saw that day)", "2024-04-08", "2025-04-08"),
                   ("1y ending 2026-02-06 (original script window)", "2025-02-06", "2026-02-06"),
                   ("full history ending 2026-12-08 (chart 2)", c_bt.dropna().index[0], "2026-12-08")]:
    print(f"  {lab}: {pl.minmax(c_bt, s0, e).loc['2025-04-08']:.2f}")

h("4b. Adjusted prices (dividend back-adjustment)")
print("Yahoo adj_close at date s = close(s) * F(s), where F depends on dividends paid after s, so it changes with later data.")
af = (raw["HYG"] / unadj["HYG"]).reindex(bt.index)
print("HYG adjustment factor range in snapshot:", round(af.min(), 4), "to", round(af.max(), 4))
diffs = []
for d in dates:
    sub_adj = unadj["HYG"].reindex(bt.index).loc[:d] * (af.loc[:d] / af.loc[d])  # adjusted as it would have looked on date d
    comp_d = -sub_adj
    z_asof = ((comp_d - comp_d.rolling(252, min_periods=60).mean()) / comp_d.rolling(252, min_periods=60).std()).clip(-3, 3).iloc[-1]
    diffs.append(abs(z_asof - z_bt.at[d, "HYG"]))
print(f"Max |z_HYG(as-of-d adjustment) - z_HYG(snapshot adjustment)| over 60 dates: {np.max(diffs):.2e}")
print("Z-scores are invariant to a common multiplicative factor, so later dividends cancel"
      + (" (confirmed numerically)." if np.max(diffs) < 1e-8 else " -- NOT confirmed, investigate."))
print("TLT and the forward-return ETFs use ratios of adjusted closes, where later factors also cancel.")
zu = -unadj["HYG"].reindex(bt.index)
zu = ((zu - zu.rolling(252, min_periods=60).mean()) / zu.rolling(252, min_periods=60).std()).clip(-3, 3)
print(f"Semantics check: corr(z_HYG on adj_close, z_HYG on raw close) = {z_bt['HYG'].corr(zu.reindex(z_bt.index)):.3f};"
      f" today adj = {z_bt['HYG'].iloc[-1]:.2f}, raw = {zu.iloc[-1]:.2f}.")

# ---------------------------------------------------------------- 5. publication lag
h("5. Publication timing")
print("VIX and SKEW settle at about 4:15pm ET (Cboe); TLT/HYG/SPY/QQQ/IWM close at 4:00pm ET.")
print("The prior backtest measured forward returns from the same 4:00pm close that produced the signal,"
      " so it assumed a trade before the signal existed (about 15 minutes of look-ahead on VIX/SKEW).")
lp = np.log(bt[["SPY", "QQQ", "IWM"]])
for a in ["SPY", "IWM"]:
    for hz in [21, 63]:
        f0 = (lp[a].shift(-hz) - lp[a]).reindex(pct_bt.index)
        f1 = (lp[a].shift(-hz - 1) - lp[a].shift(-1)).reindex(pct_bt.index)
        m = pct_bt >= 0.95
        print(f"  {a} T+{hz} mean | pct>=95: same-close {f0[m].mean()*100:+.2f}%  next-close entry {f1[m].mean()*100:+.2f}%")

# ---------------------------------------------------------------- 6. streak
h("6. The '39-day' claim")
p = pct_bt.loc["2026-09-01":]
since = p.loc["2026-10-14":]
print(f"Trading days from 2026-10-14 to 2026-12-08 inclusive: {len(since)}")
print(f"  of which pct >= 0.90: {(since >= 0.9).sum()}; pct >= 0.80: {(since >= 0.8).sum()}; min pct = {since.min():.3f} on {since.idxmin().date()}")
runs, cur = [], 0
for v in (p >= 0.9):
    cur = cur + 1 if v else 0
    runs.append(cur)
runs = pd.Series(runs, index=p.index)
print(f"Current consecutive run >= 0.90: {runs.iloc[-1]} days; longest run since Sep 1: {runs.max()} (ending {runs.idxmax().date()})")
cur80 = 0
for v in (pct_bt >= 0.8)[::-1]:
    if not v: break
    cur80 += 1
print(f"Current consecutive run >= 0.80: {cur80} days (start {pct_bt.index[-cur80].date()})")
print("Days below 0.90 since 10-14:", [f"{d.date()} {v:.3f}" for d, v in since[since < 0.9].items()])
print("\nDaily PIT percentile since 2026-10-01:")
print(pct_bt.loc["2026-10-01":].round(3).to_string())

out.__exit__(None, None, None)
text = buf.getvalue()
(pl.DATA.parent / "phase1_audit_output.txt").write_text(text)
sys.stdout.write(text)
