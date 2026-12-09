#!/usr/bin/env python3
"""Phase 2 exploratory tests (PHASE2_SPEC.md section 8). None of these can change the primary verdict.

  E1a rising vs falling stress (interaction)    E1b re-entry event study with month-matched placebos
  E2  trend interaction (below SPY 200-SMA)     E3  leave-one-out and single-component signals
  E4  other targets: IWM-SPY, HYG-beta*IEI, BAA10Y change
  E5  design variants                           E6  descriptive cell tables

Signal experiments (E1a, E2, E3, E5) run through the 30 original tests with the same walk-forward, splits and
variants as the primary run. Valid nested-model p-values exist only for squared-error tests (Clark-West); pinball
tests report skill and block CI only. BH q-values are computed across all exploratory Clark-West p-values.
Outputs: output/explore_signals.csv, explore_targets.csv, explore_reentry.csv, explore_cells.csv
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import multiprocessing as mp
import pathlib
import time
import warnings
import zlib

import numpy as np
import pandas as pd

import phase2_lib as L
import panic_core as pc  # noqa: E402  (phase2_lib puts the repo root on sys.path)
import panic_lib as pl   # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "output"
B_BOOT = 999
G = {}


# ---------------------------------------------------------------- signal construction

def raw_inputs(vix_skew="cboe"):
    y = pl.load_snapshot()
    if vix_skew == "cboe":
        vix = pd.read_csv(pl.DATA / "cboe_VIX_History_20261208.csv", parse_dates=["DATE"]).set_index("DATE")["CLOSE"]
        skew = pd.read_csv(pl.DATA / "cboe_SKEW_History_20261208.csv", parse_dates=["DATE"]).set_index("DATE")["SKEW"]
    else:
        vix, skew = y["VIX"], y["SKEW"]
    return pd.concat({"VIX": vix, "TLT": y["TLT"], "HYG": y["HYG"], "SKEW": skew}, axis=1, sort=True)


def build_variant(sessions, spec_over=None, vix_skew="cboe", move=False):
    spec = dict(pc.SPEC, **(spec_over or {}))
    raw = raw_inputs(vix_skew).loc[sessions[0]:sessions[-1]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PanicDataWarning)
        if not move:
            fr, _ = pc.build(raw, sessions=sessions, spec=spec)
            return fr["percentile"].to_numpy()
        px, _ = pc.align_to_sessions(raw, sessions)
    comp = pc.components(px, spec)
    mv = pl.load_snapshot("prices_extra_20261208.csv")["^MOVE"].reindex(sessions)
    comp["MOVE"] = mv
    c = pc.composite(pc.zscores(comp, spec))
    c = c.where(~(px.isna().any(axis=1) | mv.isna()))
    return pc.pit_percentile(c, spec["pct_min_periods"]).to_numpy()


def signal_set(base):
    fr, sess = base["frame"], base["sessions"]
    z = fr[[f"z_{c}" for c in pc.SPEC["components"]]]
    miss = fr["missing_input"].to_numpy()
    sig = {}
    for c in pc.SPEC["components"]:
        rest = [k for k in z.columns if k != f"z_{c}"]
        sig[f"E3 drop {c}"] = pc.pit_percentile(z[rest].mean(axis=1).where(z[rest].notna().all(axis=1) & ~miss)).to_numpy()
        sig[f"E3 only {c}"] = pc.pit_percentile(z[f"z_{c}"].where(~miss)).to_numpy()
    sig["E5 z126"] = build_variant(sess, {"z_window": 126})
    sig["E5 z504"] = build_variant(sess, {"z_window": 504})
    sig["E5 clip2"] = build_variant(sess, {"clip": 2.0})
    sig["E5 no clip"] = build_variant(sess, {"clip": np.inf})
    sig["E5 TLT vol 10"] = build_variant(sess, {"tlt_vol_window": 10, "tlt_vol_min_obs": 9})
    sig["E5 TLT vol 60"] = build_variant(sess, {"tlt_vol_window": 60, "tlt_vol_min_obs": 54})
    sig["E5 pct min 504"] = build_variant(sess, {"pct_min_periods": 504})
    sig["E5 MOVE (Yahoo, unverified) for TLT RV"] = build_variant(sess, move=True)
    sig["E5 Yahoo VIX/SKEW"] = build_variant(sess, vix_skew="yahoo")
    sig["E5 raw composite C"] = base["C"]

    P, C = base["P"], base["C"]
    rising = (P >= 0.9) & ((pd.Series(C) - pd.Series(C).shift(5)).to_numpy() > 0)
    sig["E1a P + P x rising"] = np.column_stack([P, P * rising])
    spy = pl.load_snapshot()["SPY"].reindex(sess)
    below = (spy < spy.rolling(200).mean()).to_numpy() & spy.rolling(200).mean().notna().to_numpy()
    sig["E2 P + P x below SMA200"] = np.column_stack([P, P * below])
    return sig


# ---------------------------------------------------------------- running a signal through the 30 tests

def _rows(label, prep, bench, sig):
    res = L.candidate_losses(prep, bench, sig)
    rng = np.random.default_rng(zlib.crc32(label.encode()))
    out = []
    for name, p in prep.items():
        r0 = res[(name, "V0")]
        bb = L.block_boot(r0["lb"], r0["lm"], max(21, 2 * p["h"]), B_BOOT, rng)
        row = dict(experiment=label, test=name, family=p["fam"], n_oos=len(r0["ii"]),
                   **{f"skill_{v}": L.skill(res[(name, v)]["lb"], res[(name, v)]["lm"]) for v in L.VARIANTS},
                   ci_lo=np.quantile(bb, .025), ci_hi=np.quantile(bb, .975), cw_p=np.nan)
        if p["fam"] in ("P2", "P3"):
            row["cw_p"] = L.clark_west(r0["lb"], r0["lm"], r0["fb"], r0["fm"], p["h"])[1]
        out.append(row)
    return out


def _run_signal(item):
    label, sig = item
    base = G["base"]
    s2 = sig if sig.ndim == 2 else sig[:, None]
    ok = np.isfinite(s2).all(1)
    if np.array_equal(ok, ~np.isnan(base["P"])):
        prep, bench = G["prep"], G["bench"]
    else:
        prep = L.prepare(dict(base, P=np.where(ok, 0.0, np.nan)))
        bench = L.benchmark_forecasts(prep)
    return _rows(label, prep, bench, np.nan_to_num(s2))


# ---------------------------------------------------------------- E4 other targets

def _target_entry(base, fam, q, h, X, y):
    valid = ~np.isnan(base["P"]) & ~np.isnan(X).any(1) & ~np.isnan(y)
    return dict(fam=fam, q=q, h=h, X=X, y=y, spl={v: L.splits(base, h, v, valid) for v in L.VARIANTS})


def e4_targets(base):
    sess = base["sessions"]
    y = pl.load_snapshot()
    ex = pl.load_snapshot("prices_extra_20261208.csv")
    lr = lambda s: np.log(s / s.shift()).reindex(sess).to_numpy()
    r_spread = base["r"]["IWM"] - base["r"]["SPY"]
    r_hyg, r_iei = lr(y["HYG"]), lr(ex["IEI"])
    a, b = pd.Series(r_hyg).shift(), pd.Series(r_iei).shift()          # returns t-252..t-1
    cov = a.rolling(252, min_periods=126).cov(b)
    beta = (cov / b.rolling(252, min_periods=126).var()).clip(0, 1.5).to_numpy()
    r_hedged_daily = r_hyg - beta * r_iei

    baa = pd.read_csv(pl.DATA / "fred_BAA10Y_20261208.csv", parse_dates=["observation_date"])
    baa = baa.set_index("observation_date")["BAA10Y"]
    baa = pd.to_numeric(baa, errors="coerce").dropna()
    baa = baa.reindex(baa.index.union(sess)).ffill().reindex(sess).to_numpy() * 100   # bp, last value on or before

    prep = {}
    for h in (21, 63):
        Xs = np.column_stack([base["VIX"], L.rv_features(r_spread)])
        ys = L.targets(r_spread, h)["R"]
        for q in (0.05, 0.10):
            prep[f"E4a IWM-SPY h{h} q{q:.2f}"] = _target_entry(base, "P1", q, h, Xs, ys)
        prep[f"E4a IWM-SPY h{h} mean"] = _target_entry(base, "P2", None, h, Xs, ys)

        n = len(sess); t = np.arange(n); e = t + 1; okk = e + h < n
        c_h, c_i = np.cumsum(np.nan_to_num(r_hyg)), np.cumsum(np.nan_to_num(r_iei))
        yh = np.full(n, np.nan)
        yh[t[okk]] = (c_h[e[okk] + h] - c_h[e[okk]]) - beta[t[okk]] * (c_i[e[okk] + h] - c_i[e[okk]])
        Xh = np.column_stack([base["VIX"], L.rv_features(r_hedged_daily)])
        for q in (0.05, 0.10):
            prep[f"E4b HYG-b*IEI h{h} q{q:.2f}"] = _target_entry(base, "P1", q, h, Xh, yh)
        prep[f"E4b HYG-b*IEI h{h} mean"] = _target_entry(base, "P2", None, h, Xh, yh)

        yb = np.full(n, np.nan)
        yb[t[okk]] = baa[e[okk] + h] - baa[e[okk]]
        db = np.r_[np.nan, np.diff(baa)]
        Xb = np.column_stack([base["VIX"], L.rv_features(db) / np.sqrt(252)])
        prep[f"E4c BAA10Y chg bp h{h} (investment grade)"] = _target_entry(base, "P2", None, h, Xb, yb)
    bench = L.benchmark_forecasts(prep)
    return pd.DataFrame(_rows("E4 targets", prep, bench, base["P"][:, None]))


# ---------------------------------------------------------------- E1b re-entry event study

def e1b_reentry(base, n_placebo=1000, rng=np.random.default_rng(7)):
    P, sess = base["P"], base["sessions"]
    hi = pd.Series(P >= 0.9, dtype=float)
    cnt = hi.shift(1).rolling(10).sum().to_numpy()
    ev = np.flatnonzero((P < 0.9) & (np.r_[False, P[:-1] >= 0.9]) & (cnt >= 5))
    valid = np.flatnonzero(~np.isnan(P))
    month = sess.month.to_numpy()
    rows = []
    for a in L.ASSETS:
        for h in (5, 21, 63):
            T = L.targets(base["r"][a], h)
            for k in ("R", "DD", "RV"):
                y = T[k]
                e = ev[~np.isnan(y[ev])]
                pool = valid[~np.isnan(y[valid])]
                by_m = {m: pool[month[pool] == m] for m in range(1, 13)}
                plac = np.array([np.mean([y[rng.choice(by_m[month[i]])] for i in e]) for _ in range(n_placebo)])
                em = y[e].mean()
                p2 = (1 + np.sum(np.abs(plac - plac.mean()) >= abs(em - plac.mean()))) / (n_placebo + 1)
                rows.append(dict(asset=a, h=h, target=k, n_events=len(e), event_mean=em, all_dates_mean=y[pool].mean(),
                                 placebo_mean=plac.mean(), placebo_q025=np.quantile(plac, .025),
                                 placebo_q975=np.quantile(plac, .975), p_two_sided=p2))
    df = pd.DataFrame(rows)
    df.attrs["events"] = [str(sess[i].date()) for i in ev]
    return df


# ---------------------------------------------------------------- E6 descriptive cells

def e6_cells(base):
    P, sess = base["P"], base["sessions"]
    eps = L.episodes(P)
    samples = {"all (2008-07+)": np.ones(len(P), bool),
               "ex 2008/2020": ~np.isin(sess.year, (2008, 2020)),
               "ex first 3 years (2011-07+)": sess >= pd.Timestamp("2011-07-01"),
               "eval 2013+": sess >= L.EVAL_START}
    rows = []
    for a in L.ASSETS:
        for h in (5, 21, 63):
            T = L.targets(base["r"][a], h)
            for sname, m in samples.items():
                for thr in (0.80, 0.90, 0.95):
                    ok = m & ~np.isnan(P) & ~np.isnan(T["R"])
                    cell = ok & (P >= thr)
                    idx = np.flatnonzero(cell)
                    n_ep = sum(1 for s, e in eps if np.any((idx >= s) & (idx <= (e if e is not None else len(P)))))
                    rows.append(dict(asset=a, h=h, sample=sname, cell=f"p>={thr:.2f}", n_days=int(cell.sum()),
                                     n_episodes=n_ep, R_cell=T["R"][cell].mean(), R_all=T["R"][ok].mean(),
                                     DD_cell=T["DD"][cell].mean(), DD_all=T["DD"][ok].mean(),
                                     RV_cell=T["RV"][cell].mean(), RV_all=T["RV"][ok].mean(),
                                     R_q05_cell=np.quantile(T["R"][cell], .05) if cell.any() else np.nan,
                                     R_q05_all=np.quantile(T["R"][ok], .05)))
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    base = L.load_base()
    G["base"] = base
    G["prep"] = L.prepare(base)
    G["bench"] = L.benchmark_forecasts(G["prep"])
    sigs = signal_set(base)
    print(f"{len(sigs)} signals built in {time.time() - t0:.0f}s", flush=True)
    rows = []
    with mp.get_context("fork").Pool(4) as pool:
        for k, r in enumerate(pool.imap_unordered(_run_signal, list(sigs.items())), 1):
            rows += r
            print(f"signals: {k}/{len(sigs)} ({r[0]['experiment']}) {time.time() - t0:.0f}s", flush=True)
    sig_df = pd.DataFrame(rows)
    tgt_df = e4_targets(base)
    print(f"E4 done {time.time() - t0:.0f}s", flush=True)
    allp = pd.concat([sig_df, tgt_df])
    m = allp.cw_p.notna()
    allp.loc[m, "bh_q"] = L.bh(allp.cw_p[m])
    allp[allp.experiment != "E4 targets"].to_csv(OUT / "explore_signals.csv", index=False)
    allp[allp.experiment == "E4 targets"].to_csv(OUT / "explore_targets.csv", index=False)

    re = e1b_reentry(base)
    re.to_csv(OUT / "explore_reentry.csv", index=False)
    print("re-entry events:", re.attrs["events"])
    e6_cells(base).to_csv(OUT / "explore_cells.csv", index=False)
    print(f"all done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
