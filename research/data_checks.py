#!/usr/bin/env python3
"""Pre-Phase-2 data checks: MOVE / IEI / BAA10Y coverage and the fixed index vs the Phase 1 backtest series.

Writes research/data_checks_output.txt.
"""
import io, sys, contextlib, pathlib, warnings
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import panic_core as pc
import panic_lib as pl

buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    sessions = pc.nyse_sessions("2006-01-03", "2026-12-08")
    extra = pd.read_csv(pl.DATA / "prices_extra_20261208.csv", parse_dates=["date"])
    baa = pd.read_csv(pl.DATA / "fred_BAA10Y_20261208.csv", parse_dates=["observation_date"]).set_index("observation_date")["BAA10Y"]
    baa = pd.to_numeric(baa, errors="coerce")

    def coverage(name, s):
        s = s.dropna().loc[sessions[0]:]
        sess = sessions[sessions >= s.index.min()]
        miss = sess.difference(s.index)
        off = s.index.difference(sessions)
        rep = s.diff() == 0
        runs = rep.groupby((~rep).cumsum()).sum()
        r = np.log(s).diff() if (s > 0).all() else s.diff()
        print(f"{name}: {s.index.min().date()} to {s.index.max().date()}, {len(s)} obs; missing NYSE sessions {len(miss)}"
              f" (by year {pd.Series(1, index=miss).groupby(miss.year).sum().to_dict() if len(miss) else {}}); off-session rows {len(off)};"
              f" identical consecutive {int(rep.sum())}, runs of 3+ identical {int((runs >= 2).sum())}, longest run {int(runs.max()) + 1};"
              f" |daily change| > 8 sd: {int((r.abs() > 8 * r.std()).sum())}")

    print("## New inputs\n")
    for t, nm in [("^MOVE", "MOVE (Yahoo)"), ("IEI", "IEI adj_close (Yahoo)")]:
        coverage(nm, extra[extra.ticker == t].set_index("date")["adj_close"])
    coverage("BAA10Y (FRED, Moody's Baa minus 10Y, investment grade)", baa)
    mv = extra[extra.ticker == "^MOVE"].set_index("date")["adj_close"].dropna()
    print("MOVE largest daily changes:", {str(k.date()): round(v, 1) for k, v in mv.diff().abs().nlargest(5).items()})
    print("No official or second free source for MOVE history was found (ICE does not publish one), so MOVE values cannot be cross-checked.")

    print("\n## Fixed index (panic_core, Cboe VIX/SKEW, NYSE calendar) vs Phase 1 backtest series (Yahoo, inner join)\n")
    raw_y = pl.load_snapshot()
    cb_vix = pd.read_csv(pl.DATA / "cboe_VIX_History_20261208.csv", parse_dates=["DATE"]).set_index("DATE")["CLOSE"]
    cb_skew = pd.read_csv(pl.DATA / "cboe_SKEW_History_20261208.csv", parse_dates=["DATE"]).set_index("DATE")["SKEW"]
    raw_c = pd.concat({"VIX": cb_vix, "TLT": raw_y["TLT"], "HYG": raw_y["HYG"], "SKEW": cb_skew}, axis=1, sort=True).loc["2006-01-03":"2026-12-08"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", pc.PanicDataWarning)
        new, rep = pc.build(raw_c, sessions=sessions)
        new_y, _ = pc.build(raw_y[list(pc.RAW_INPUTS)], sessions=sessions, warn=False)
    for m in w:
        print("warning:", m.message)
    bt = raw_y[["VIX", "TLT", "HYG", "SKEW", "SPY", "QQQ", "IWM"]].dropna()
    old_c = pl.composite(bt); old_p = pl.pit_percentile(old_c)
    for lab, fr in [("fixed core, Cboe inputs", new), ("fixed core, Yahoo inputs", new_y)]:
        j = pd.concat([fr["composite"].rename("n"), old_c.rename("o"), fr["percentile"].rename("pn"), old_p.rename("po")], axis=1, sort=True).dropna()
        print(f"{lab}: valid sessions {int(fr['composite'].notna().sum())}, flagged missing {int(fr['missing_input'].sum())};"
              f" corr with Phase 1 composite {j.n.corr(j.o):.4f}; top-decile disagreements {int(((j.pn >= .9) != (j.po >= .9)).sum())} of {len(j)};"
              f" today composite {fr['composite'].iloc[-1]:+.3f}, percentile {fr['percentile'].iloc[-1]*100:.2f}")
    print(f"First valid percentile (fixed core, Cboe): {new['percentile'].first_valid_index().date()}")
    p = new["percentile"].loc["2026-10-14":]
    run = 0
    for v in p[::-1]:
        if v >= 0.9: run += 1
        else: break
    print(f"Since 2026-10-14: {len(p)} sessions, {(p >= .9).sum()} at/above 90th; current run at/above 90th: {run}")

text = buf.getvalue()
(pl.DATA.parent / "data_checks_output.txt").write_text(text)
print(text)
