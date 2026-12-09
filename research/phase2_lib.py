"""Phase 2 harness: targets, walk-forward models, losses, bootstraps, null surrogates and the pass rule.

Implements research/PHASE2_SPEC.md. Nothing here looks at the real signal's out-of-sample results unless a
caller passes the real signal to `run_all`.
"""
from __future__ import annotations

import pathlib
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.quantile_regression import QuantReg
from statsmodels.tools.sm_exceptions import ConvergenceWarning, IterationLimitWarning

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import panic_core as pc  # noqa: E402
import panic_lib as pl   # noqa: E402

ASSETS = ("SPY", "QQQ", "IWM")
EVAL_START = pd.Timestamp("2013-01-01")
EMBARGO = 5
RV_FLOOR = 0.005
THRESH = {"P1": 0.01, "P2": 0.02, "P3": 0.02}
TESTS = ([("P1", a, h, q) for a in ASSETS for h in (5, 21, 63) for q in (0.05, 0.10)]
         + [("P2", a, h, None) for a in ASSETS for h in (21, 63)]
         + [("P3", a, h, None) for a in ASSETS for h in (21, 63)])
TEST_NAMES = [f"{f} {a} h{h}" + (f" q{q:.2f}" if q else "") for f, a, h, q in TESTS]
PRIMARY = ("P3 SPY h21", "P3 QQQ h21", "P3 IWM h21")     # approved 2026-12-09 after the power check
VARIANTS = {
    "V0": dict(train_start="2008-07-02", excl=()),
    "V1": dict(train_start="2011-07-01", excl=()),
    "V2": dict(train_start="2008-07-02", excl=(2008, 2020)),
    "V3": dict(train_start="2011-07-01", excl=(2008, 2020)),
}
warnings.simplefilter("ignore", ConvergenceWarning)
warnings.simplefilter("ignore", IterationLimitWarning)
warnings.simplefilter("ignore", RuntimeWarning)


# ---------------------------------------------------------------- data

def load_base(snapshot="prices_20261208.csv", vix_skew="cboe"):
    sessions = pc.nyse_sessions(pc.SPEC["history_start"], "2026-12-08")
    y = pl.load_snapshot(snapshot)
    if vix_skew == "cboe":
        vix = pd.read_csv(pl.DATA / "cboe_VIX_History_20261208.csv", parse_dates=["DATE"]).set_index("DATE")["CLOSE"]
        skew = pd.read_csv(pl.DATA / "cboe_SKEW_History_20261208.csv", parse_dates=["DATE"]).set_index("DATE")["SKEW"]
    else:
        vix, skew = y["VIX"], y["SKEW"]
    raw = pd.concat({"VIX": vix, "TLT": y["TLT"], "HYG": y["HYG"], "SKEW": skew}, axis=1, sort=True)
    return base_from_raw(raw, y[list(ASSETS)], sessions)


def base_from_raw(raw, etf_closes, sessions):
    raw = raw.loc[sessions[0]:sessions[-1]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PanicDataWarning)
        frame, _ = pc.build(raw, sessions=sessions)
    px = etf_closes[list(ASSETS)].reindex(sessions)
    r = np.log(px / px.shift())
    return dict(sessions=sessions, frame=frame, P=frame["percentile"].to_numpy(), C=frame["composite"].to_numpy(),
                VIX=frame["VIX"].to_numpy(), TLTRV=frame["comp_MOVE"].to_numpy(),
                r={a: r[a].to_numpy() for a in ASSETS})


# ---------------------------------------------------------------- features and targets

def rv_features(r):
    s = pd.Series(r)
    return np.column_stack([np.abs(r) * np.sqrt(252),
                            np.sqrt(252 * (s ** 2).rolling(5).mean()).to_numpy(),
                            np.sqrt(252 * (s ** 2).rolling(22).mean()).to_numpy()])


def targets(r, h, lag=1):
    """Forward return, max drawdown and realized vol from entry close t+lag over the next h sessions."""
    n = len(r)
    rr = np.nan_to_num(r)
    c = np.r_[np.cumsum(rr)]
    c2 = np.cumsum(rr ** 2)
    out = {k: np.full(n, np.nan) for k in ("R", "DD", "RV")}
    t = np.arange(n)
    e = t + lag
    ok = e + h < n
    te, ee = t[ok], e[ok]
    out["R"][te] = c[ee + h] - c[ee]
    out["RV"][te] = np.sqrt(252 * (c2[ee + h] - c2[ee]) / h)
    m = pd.Series(c).rolling(h).min().to_numpy()      # m[j] = min(c[j-h+1..j])
    out["DD"][te] = np.exp(m[ee + h] - c[ee]) - 1
    return out


def design(base, asset, family, r=None):
    """Benchmark (B3) feature matrix and target dict for one asset."""
    r = base["r"][asset] if r is None else r
    X = np.column_stack([base["VIX"], rv_features(r)])
    if family == "P3":
        X = np.log(np.maximum(X / np.array([100.0, 1, 1, 1]), RV_FLOOR))
    return X


# ---------------------------------------------------------------- walk-forward splits

def splits(base, h, variant, valid):
    sess = base["sessions"]
    n = len(sess)
    years = sess.year.to_numpy()
    v = VARIANTS[variant]
    excl = np.isin(years, v["excl"])
    touches = excl.copy()
    if v["excl"]:
        ex_idx = np.flatnonzero(excl)
        for k in range(1, h + 2):                       # window [t, t+1+h] touches an excluded session
            touches[np.clip(ex_idx - k, 0, n - 1)] = True
    idx = np.arange(n)
    train_ok = valid & (sess >= pd.Timestamp(v["train_start"])) & ~touches
    out = []
    for y in range(EVAL_START.year, sess[-1].year + 1):
        ys = np.flatnonzero(years == y)
        if not len(ys):
            continue
        R = ys[0]
        tr = idx[train_ok & (idx + 1 + h <= R - EMBARGO)]
        te = ys[valid[ys] & ~touches[ys]]
        if len(te) and len(tr) > 200:
            out.append((tr, te))
    return out


# ---------------------------------------------------------------- models

def _std(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    return np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd]), np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd])


def fit_predict(family, q, Xtr, ytr, Xte):
    A, B = _std(Xtr, Xte)
    if family == "P1":
        beta = QuantReg(ytr, A).fit(q=q, max_iter=1000, p_tol=1e-6).params
    elif family == "P3":
        beta = np.linalg.lstsq(A, np.log(np.maximum(ytr, RV_FLOOR)), rcond=None)[0]
    else:
        beta = np.linalg.lstsq(A, ytr, rcond=None)[0]
    return B @ beta


def loss(family, q, y, f):
    if family == "P1":
        u = y - f
        return u * (q - (u < 0))
    if family == "P3":
        return (np.log(np.maximum(y, RV_FLOOR)) - f) ** 2
    return (y - f) ** 2


def walk_forward(family, q, X, y, sig, spl):
    """Returns OOS index array, benchmark forecasts and candidate forecasts (candidate only if sig is given)."""
    ii, fb, fm = [], [], []
    for tr, te in spl:
        ii.append(te)
        fb.append(fit_predict(family, q, X[tr], y[tr], X[te]))
        if sig is not None:
            Xm = np.column_stack([X, sig])
            fm.append(fit_predict(family, q, Xm[tr], y[tr], Xm[te]))
    ii = np.concatenate(ii)
    return ii, np.concatenate(fb), (np.concatenate(fm) if sig is not None else None)


# ---------------------------------------------------------------- run one signal through all tests

def prepare(base, r_override=None, lag=1):
    """Precompute per-test design matrices, targets, validity masks and splits (signal-independent)."""
    sig_ok = ~np.isnan(base["P"])
    prep = {}
    cache_X, cache_T = {}, {}
    for (fam, a, h, q), name in zip(TESTS, TEST_NAMES):
        r = base["r"][a] if r_override is None else r_override[a]
        key = (a, fam == "P3")
        if key not in cache_X:
            cache_X[key] = design(base, a, fam, r)
        if (a, h) not in cache_T:
            cache_T[(a, h)] = targets(r, h, lag)
        X = cache_X[key]
        y = cache_T[(a, h)][{"P1": "R", "P2": "DD", "P3": "RV"}[fam]]
        valid = sig_ok & ~np.isnan(X).any(1) & ~np.isnan(y)
        prep[name] = dict(fam=fam, q=q, h=h, X=X, y=y,
                          spl={v: splits(base, h, v, valid) for v in VARIANTS})
    return prep


def benchmark_forecasts(prep, variants=tuple(VARIANTS)):
    out = {}
    for name, p in prep.items():
        for v in variants:
            ii, fb, _ = walk_forward(p["fam"], p["q"], p["X"], p["y"], None, p["spl"][v])
            out[(name, v)] = (ii, fb, loss(p["fam"], p["q"], p["y"][ii], fb))
    return out


def candidate_losses(prep, bench, sig, variants=tuple(VARIANTS)):
    """For each test and variant: OOS index, benchmark loss, candidate loss, benchmark and candidate forecasts."""
    res = {}
    for name, p in prep.items():
        for v in variants:
            ii, fb, lb = bench[(name, v)]
            Xm = np.column_stack([p["X"], sig])
            fm = np.concatenate([fit_predict(p["fam"], p["q"], Xm[tr], p["y"][tr], Xm[te]) for tr, te in p["spl"][v]])
            res[(name, v)] = dict(ii=ii, lb=lb, lm=loss(p["fam"], p["q"], p["y"][ii], fm), fb=fb, fm=fm)
    return res


def skill(lb, lm):
    return 1 - lm.sum() / lb.sum()


# ---------------------------------------------------------------- episodes and bootstraps

def episodes(pct):
    """(start, end) index pairs: start when pct crosses >= 0.90, end when it falls below 0.50 (end=None if ongoing)."""
    eps, on, s = [], False, None
    for i, v in enumerate(pct):
        if np.isnan(v):
            continue
        if not on and v >= 0.9:
            on, s = True, i
        elif on and v < 0.5:
            eps.append((s, i)); on = False
    if on:
        eps.append((s, None))
    return eps


def n_episodes(eps, ii):
    lo, hi = ii.min(), ii.max()
    return sum(1 for s, e in eps if e is not None and e >= lo and s <= hi)


def block_boot(lb, lm, L, B, rng):
    n = len(lb)
    k = int(np.ceil(n / L))
    cb = np.r_[0, np.cumsum(np.r_[lb, lb[:L]])]
    cm = np.r_[0, np.cumsum(np.r_[lm, lm[:L]])]
    st = rng.integers(0, n, size=(B, k))
    sb = (cb[st + L] - cb[st]).sum(1)
    sm = (cm[st + L] - cm[st]).sum(1)
    return 1 - sm / sb


def episode_boot(lb, lm, ii, eps, h, B, rng):
    stress = np.zeros(len(ii), bool)
    for s, e in eps:
        hi = (ii.max() if e is None else e + h)
        stress |= (ii >= s) & (ii <= hi)
    seg = np.r_[0, np.cumsum(np.diff(stress.astype(int)) != 0)]
    ids = np.unique(seg)
    sb = np.bincount(seg, lb)[ids]; sm = np.bincount(seg, lm)[ids]
    typ = np.array([stress[seg == i][0] for i in ids])
    tot_b = np.zeros(B); tot_m = np.zeros(B)
    for t in (True, False):
        g = np.flatnonzero(typ == t)
        if not len(g):
            continue
        pick = g[rng.integers(0, len(g), size=(B, len(g)))]
        tot_b += sb[pick].sum(1); tot_m += sm[pick].sum(1)
    return 1 - tot_m / tot_b


def clark_west(lb_sq_err, lm_sq_err, fb, fm, h):
    """One-sided Clark-West (2007) MSE-adjusted test with Newey-West HAC (lag h). For squared-error families only."""
    d = lb_sq_err - (lm_sq_err - (fb - fm) ** 2)
    n = len(d); dc = d - d.mean()
    lr = dc @ dc / n
    for k in range(1, h + 1):
        lr += 2 * (1 - k / (h + 1)) * (dc[k:] @ dc[:-k]) / n
    t = d.mean() / np.sqrt(lr / n)
    return t, 1 - stats.norm.cdf(t)


def holm(p):
    p = np.asarray(p); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0
    for rank, j in enumerate(order):
        run = max(run, (m - rank) * p[j]); adj[j] = min(1, run)
    return adj


# ---------------------------------------------------------------- the pass rule

def bh(p):
    p = np.asarray(p); m = len(p); order = np.argsort(p)
    q = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m); out[order] = np.minimum(q, 1)
    return out


def evaluate(res, sig_pct, null_skills, B_boot, rng, variants=tuple(VARIANTS), primary=None):
    """Apply the spec's pass rule. null_skills: array (n_null, n_tests) of V0 skills under the null generator.

    primary=None treats all 30 tests as primary (the design used by the size and power simulations).
    Otherwise Holm and the MDE use only the named primary tests; the rest are demoted: their p_holm is
    the BH q-value across the demoted tests and they can never PASS.
    """
    eps = episodes(sig_pct)
    is_primary = np.array([primary is None or n in primary for n in TEST_NAMES])
    m_prim, m_dem = is_primary.sum(), (~is_primary).sum()
    rows = []
    for j, (name, (fam, a, h, q)) in enumerate(zip(TEST_NAMES, TESTS)):
        r0 = res[(name, "V0")]
        sk = {v: skill(res[(name, v)]["lb"], res[(name, v)]["lm"]) for v in variants}
        L = max(21, 2 * h)
        bb = block_boot(r0["lb"], r0["lm"], L, B_boot, rng)
        eb = episode_boot(r0["lb"], r0["lm"], r0["ii"], eps, h, B_boot, rng)
        p_null = (1 + np.sum(null_skills[:, j] >= sk["V0"])) / (1 + len(null_skills))
        se = bb.std()
        rows.append(dict(test=name, family=fam, skill=sk["V0"], **{f"skill_{v}": sk[v] for v in variants},
                         ci_block=(np.quantile(bb, .025), np.quantile(bb, .975)),
                         ci_episode=(np.quantile(eb, .025), np.quantile(eb, .975)),
                         p_null=p_null, n_ep=n_episodes(eps, r0["ii"]), n_eff=len(r0["ii"]) / h,
                         mde=(stats.norm.ppf(1 - 0.05 / (m_prim if is_primary[j] else m_dem))
                              + stats.norm.ppf(0.8)) * se))
    df = pd.DataFrame(rows)
    df["role"] = np.where(is_primary, "primary", "demoted")
    df["p_holm"] = np.nan
    df.loc[is_primary, "p_holm"] = holm(df.p_null[is_primary])
    if m_dem:
        df.loc[~is_primary, "p_holm"] = bh(df.p_null[~is_primary])
    th = df.family.map(THRESH)
    c = pd.DataFrame({
        "c1_effect": df.skill >= th,
        "c2_holm": np.where(is_primary, df.p_holm < 0.05, df.p_holm < 0.10),
        "c3_ci": (df.ci_block.str[0] > 0) & (df.ci_episode.str[0] > 0),
        "c4_variants": (df[[f"skill_{v}" for v in variants]] > 0).all(1),
        "c5_episodes": df.n_ep >= 8,
    })
    df = pd.concat([df, c], axis=1)
    df["meets_rule"] = c.all(1)
    df["pass"] = df.meets_rule & is_primary
    df["underpowered"] = ~df["pass"] & (df.ci_block.str[0] <= 0) & (df.ci_block.str[1] >= th)
    return df


# ---------------------------------------------------------------- null-signal generators

def residual_parts(base):
    ok = ~np.isnan(base["P"])
    P, V = base["P"][ok], base["VIX"][ok]
    A = np.column_stack([np.ones(ok.sum()), V])
    coef = np.linalg.lstsq(A, P, rcond=None)[0]
    return ok, coef, P - A @ coef


def aaft(e, rng):
    """Amplitude-adjusted Fourier surrogate: same autocorrelation (approximately) and same marginal values as e."""
    n = len(e)
    g = np.sort(rng.standard_normal(n))[np.argsort(np.argsort(e))]
    F = np.fft.rfft(g)
    ph = rng.uniform(0, 2 * np.pi, len(F)); ph[0] = 0
    s = np.fft.irfft(np.abs(F) * np.exp(1j * ph), n)
    return np.sort(e)[np.argsort(np.argsort(s))]


def circ_shift(e, rng):
    k = rng.integers(252, len(e) - 252)
    return np.roll(e, k)


def null_signal(base, gen, rng, parts=None):
    ok, coef, e = parts or residual_parts(base)
    es = aaft(e, rng) if gen == "aaft" else circ_shift(e, rng)
    s = np.full(len(base["P"]), np.nan)
    s[ok] = coef[0] + coef[1] * base["VIX"][ok] + es
    zres = np.zeros(len(base["P"]))
    zres[ok] = (es - es.mean()) / es.std()
    return s, zres


def expanding_pct(x):
    s = pd.Series(x)
    return s.dropna().expanding(min_periods=252).rank(pct=True).reindex(s.index).to_numpy()
