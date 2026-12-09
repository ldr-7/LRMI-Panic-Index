#!/usr/bin/env python3
"""Size and power checks for the Phase 2 pass rule. Never fits the real signal.

Stages (run in order):
  diag   surrogate diagnostics: correlation with VIX and autocorrelation, real vs simulated
  null   null distribution of V0 skill for all 30 tests (AAFT surrogates)          -> output/null_skills.npy
  size   full pass rule on null signals from a different generator (circular shift) -> output/size_*.csv
  power  full pass rule with planted vol effects of several sizes                   -> output/power_*.csv
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one BLAS thread per worker; 4 workers on 4 cores
import argparse, json, multiprocessing as mp, pathlib, time
import numpy as np
import pandas as pd
import phase2_lib as L

OUT = pathlib.Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)
G = {}


def init_globals(lag=1):
    G["base"] = L.load_base()
    G["parts"] = L.residual_parts(G["base"])
    G["prep"] = L.prepare(G["base"], lag=lag)
    t = time.time()
    G["bench"] = L.benchmark_forecasts(G["prep"])
    print(f"benchmark forecasts cached in {time.time() - t:.0f}s", flush=True)


def acf(x, lags):
    x = x[~np.isnan(x)]; x = x - x.mean()
    return [float(x[k:] @ x[:-k] / (x @ x)) for k in lags]


def stage_diag(n=50):
    base, parts = G["base"], G["parts"]
    lags = [1, 5, 21, 63, 252]
    ok = ~np.isnan(base["P"])
    rows = [dict(series="real percentile", corr_vix=np.corrcoef(base["P"][ok], base["VIX"][ok])[0, 1],
                 **{f"acf{k}": v for k, v in zip(lags, acf(base["P"], lags))})]
    for gen in ("aaft", "shift"):
        sims = []
        for i in range(n):
            s, _ = L.null_signal(base, gen, np.random.default_rng(10_000 + i), parts)
            sims.append([np.corrcoef(s[ok], base["VIX"][ok])[0, 1]] + acf(s, lags))
        m = np.mean(sims, 0); sd = np.std(sims, 0)
        rows.append(dict(series=f"null {gen} (mean of {n})", corr_vix=m[0], **{f"acf{k}": v for k, v in zip(lags, m[1:])}))
        rows.append(dict(series=f"null {gen} (sd)", corr_vix=sd[0], **{f"acf{k}": v for k, v in zip(lags, sd[1:])}))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "surrogate_diagnostics.csv", index=False)
    print(df.round(3).to_string(index=False))


def _null_one(i):
    s, _ = L.null_signal(G["base"], "aaft", np.random.default_rng(1_000_000 + i), G["parts"])
    res = L.candidate_losses(G["prep"], G["bench"], s, variants=("V0",))
    return [L.skill(res[(n, "V0")]["lb"], res[(n, "V0")]["lm"]) for n in L.TEST_NAMES]


def stage_null(B):
    t = time.time()
    with mp.get_context("fork").Pool(4) as pool:
        sk = np.array(pool.map(_null_one, range(B), chunksize=4))
    np.save(OUT / "null_skills.npy", sk)
    q = pd.DataFrame({"test": L.TEST_NAMES, "null_mean": sk.mean(0), "null_q95": np.quantile(sk, .95, 0),
                      "null_q99": np.quantile(sk, .99, 0), "null_max": sk.max(0)})
    q.to_csv(OUT / "null_quantiles.csv", index=False)
    print(f"null: {B} replicates in {time.time() - t:.0f}s")
    print(q.round(4).to_string(index=False))


def _full_rule(sig, zres_unused, prep, bench, seed):
    res = L.candidate_losses(prep, bench, sig)
    null = np.load(OUT / "null_skills.npy")
    return L.evaluate(res, L.expanding_pct(sig), null, 999, np.random.default_rng(seed))


def _size_one(i):
    s, _ = L.null_signal(G["base"], "shift", np.random.default_rng(2_000_000 + i), G["parts"])
    df = _full_rule(s, None, G["prep"], G["bench"], 3_000_000 + i)
    df["rep"] = i
    return df


def summarize(all_df, label):
    crit = ["c1_effect", "c2_holm", "c3_ci", "c4_variants", "c5_episodes"]
    rep = all_df.groupby("rep")
    fam = all_df.groupby(["rep", "family"])["pass"].any().unstack()
    out = {
        "replicates": int(all_df.rep.nunique()),
        "P(any primary test passes)": float(rep["pass"].any().mean()),
        **{f"P(any {f} test passes)": float(fam[f].mean()) for f in ["P1", "P2", "P3"]},
        "mean share of tests passing": float(all_df["pass"].mean()),
        **{f"share of tests meeting {c}": float(all_df[c].mean()) for c in crit},
        "share of tests labelled underpowered": float(all_df["underpowered"].mean()),
        "median V0 skill by family": all_df.groupby("family")["skill"].median().round(4).to_dict(),
        "median MDE by family": all_df.groupby("family")["mde"].median().round(4).to_dict(),
    }
    print(label, json.dumps(out, indent=1))
    return out


def _pmap(fn, jobs, label):
    out, t = [], time.time()
    with mp.get_context("fork").Pool(4) as pool:
        for k, r in enumerate(pool.imap_unordered(fn, jobs), 1):
            out.append(r)
            if k % 10 == 0 or k == len(jobs):
                print(f"{label}: {k}/{len(jobs)} in {time.time() - t:.0f}s", flush=True)
    return out


def stage_size(R):
    t = time.time()
    dfs = _pmap(_size_one, list(range(R)), "size")
    all_df = pd.concat(dfs)
    all_df.to_csv(OUT / "size_tests.csv", index=False)
    s = summarize(all_df, f"SIZE ({time.time() - t:.0f}s)")
    (OUT / "size_summary.json").write_text(json.dumps(s, indent=1))


def _power_one(args):
    kappa, i = args
    base = G["base"]
    s, z = L.null_signal(base, "shift", np.random.default_rng(4_000_000 + i), G["parts"])
    zl = np.r_[0, z[:-1]]                        # effect on day u driven by the signal known at close u-1
    mult = np.exp(kappa * zl - kappa ** 2)
    r2 = {a: base["r"][a] * mult for a in L.ASSETS}
    prep = L.prepare(base, r_override=r2)
    bench = L.benchmark_forecasts(prep)
    df = _full_rule(s, None, prep, bench, 5_000_000 + i)
    df["rep"] = i; df["kappa"] = kappa
    return df


def stage_power(kappas, R):
    t = time.time()
    jobs = [(k, i) for k in kappas for i in range(R)]
    dfs = _pmap(_power_one, jobs, "power")
    all_df = pd.concat(dfs)
    all_df.to_csv(OUT / "power_tests.csv", index=False)
    summ = {}
    for k in kappas:
        summ[str(k)] = summarize(all_df[all_df.kappa == k], f"POWER kappa={k}")
    (OUT / "power_summary.json").write_text(json.dumps(summ, indent=1))
    print(f"power done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["diag", "null", "size", "power"])
    ap.add_argument("--B", type=int, default=1999)
    ap.add_argument("--R", type=int, default=200)
    ap.add_argument("--kappas", type=float, nargs="*", default=[0.1, 0.2, 0.35, 0.5])
    a = ap.parse_args()
    if a.stage == "power":
        G["base"] = L.load_base(); G["parts"] = L.residual_parts(G["base"])
        stage_power(a.kappas, a.R)
    else:
        init_globals()
        {"diag": lambda: stage_diag(), "null": lambda: stage_null(a.B), "size": lambda: stage_size(a.R)}[a.stage]()
