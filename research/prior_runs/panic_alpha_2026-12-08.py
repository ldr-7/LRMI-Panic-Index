import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd, yfinance as yf, statsmodels.api as sm

H = [1, 5, 10, 21, 63, 126, 252]
ASSETS = ["SPY", "QQQ", "IWM"]
T = {"VIX": "^VIX", "TLT": "TLT", "HYG": "HYG", "SKEW": "^SKEW", "SPY": "SPY", "QQQ": "QQQ", "IWM": "IWM"}

px = yf.download(list(T.values()), start="2006-06-01", auto_adjust=True, progress=False)["Close"]
px = px.rename(columns={v: k for k, v in T.items()}).dropna()

# ---------- point-in-time Panic composite ----------
comp = pd.DataFrame({
    "VIX": px.VIX,
    "MOVE": np.log(px.TLT / px.TLT.shift()).rolling(20).std() * np.sqrt(252),
    "HYG": -px.HYG,
    "SKEW": px.SKEW,
})
z = ((comp - comp.rolling(252, min_periods=60).mean()) / comp.rolling(252, min_periods=60).std()).clip(-3, 3)
C = z.mean(axis=1).dropna()
pct = C.expanding(min_periods=252).rank(pct=True).dropna()          # PIT percentile, no look-ahead
full_idx = 10 * (C - C.min()) / (C.max() - C.min())                   # chart scale (look-ahead, display only)
df = pd.DataFrame({"C": C, "pct": pct, "idx": full_idx}).join(px[ASSETS]).join(z.add_prefix("z_")).dropna()

lp = np.log(df[ASSETS])
for a in ASSETS:
    r1 = lp[a].diff()
    df[f"{a}_rv21"] = r1.rolling(21).std() * np.sqrt(252)
    df[f"{a}_frv21"] = r1[::-1].rolling(21).std()[::-1].shift(-1) * np.sqrt(252)
    for h in H:
        df[f"{a}_f{h}"] = lp[a].shift(-h) - lp[a]
        fut_min = lp[a][::-1].rolling(h, min_periods=1).min()[::-1].shift(-1)
        df[f"{a}_mdd{h}"] = np.exp(fut_min - lp[a]) - 1
df["IWM_SPY_f63"] = df.IWM_f63 - df.SPY_f63
df["QQQ_SPY_f63"] = df.QQQ_f63 - df.SPY_f63
df["dC20"] = df.C.diff(20)
df["elev63"] = (df.pct >= 0.8).rolling(63).mean()

now = df.iloc[-1]
run = 0
for v in df.pct[::-1]:
    if v >= 0.8: run += 1
    else: break
state = dict(date=str(df.index[-1].date()), C=round(now.C, 3), pct=round(now.pct, 4), idx=round(now.idx, 2),
             dC20=round(now.dC20, 3), elev63=round(now.elev63, 3), run_ge80=run,
             z={k: round(now[f"z_{k}"], 2) for k in ["VIX", "MOVE", "HYG", "SKEW"]},
             rv21={a: round(now[f"{a}_rv21"], 3) for a in ASSETS})
print("STATE", json.dumps(state))

def nw(y, X, lags):
    m = sm.OLS(y, sm.add_constant(X), missing="drop").fit(cov_type="HAC", cov_kwds={"maxlags": max(lags, 1)})
    return m

# ---------- 1. Conditional forward returns by PIT percentile bucket ----------
bins = [0, .2, .4, .6, .8, .9, .95, 1.0001]
labels = ["0-20", "20-40", "40-60", "60-80", "80-90", "90-95", "95-100"]
df["bucket"] = pd.cut(df.pct, bins, labels=labels, right=False)
cond = {}
for a in ASSETS:
    cond[a] = {}
    for h in H:
        col = f"{a}_f{h}"
        d = df[[col, "bucket", "pct"]].dropna()
        uncond = d[col].mean()
        rows = []
        for b in labels:
            s = d.loc[d.bucket == b, col]
            rows.append(dict(bucket=b, n=int(len(s)), eff_n=round(len(s) / h, 1), mean=s.mean(), median=s.median(),
                             hit=(s > 0).mean(), p5=s.quantile(.05)))
        dummy = (d.pct >= 0.9).astype(float)
        m = nw(d[col], dummy, h)
        cond[a][h] = dict(uncond=uncond, rows=rows, top10_excess=m.params.iloc[1], top10_t=m.tvalues.iloc[1])

# ---------- 2. Circular-shift placebo test (preserves autocorrelation) ----------
rng = np.random.default_rng(7)
placebo = {}
for a in ASSETS:
    for h in [21, 63, 126]:
        d = df[[f"{a}_f{h}", "pct"]].dropna()
        y, sig = d.iloc[:, 0].values, (d.pct.values >= 0.9)
        obs = y[sig].mean() - y[~sig].mean()
        n = len(y); null = []
        for _ in range(2000):
            k = rng.integers(252, n - 252)
            s2 = np.roll(sig, k); null.append(y[s2].mean() - y[~s2].mean())
        placebo[f"{a}_{h}"] = dict(obs=obs, p=(np.sum(np.array(null) >= obs) + 1) / 2001)

# ---------- 3. Predictive regressions: level + change, NW-HAC; OOS R2 (Campbell-Thompson) ----------
preg, oos = {}, {}
for a in ASSETS:
    for h in [21, 63, 126, 252]:
        col = f"{a}_f{h}"
        d = df[[col, "C", "dC20"]].dropna()
        m = nw(d[col], d[["C", "dC20"]], h)
        preg[f"{a}_{h}"] = dict(bC=m.params.C, tC=m.tvalues.C, bdC=m.params.dC20, tdC=m.tvalues.dC20, r2=m.rsquared)
        y, x = d[col].values, d.C.values
        start = 252 * 4; e_m, e_h = [], []
        for t in range(start, len(d), 5):
            tr = t - h                                  # only use targets realized by t
            if tr < 252: continue
            b = np.polyfit(x[:tr], y[:tr], 1)
            e_m.append((y[t] - np.polyval(b, x[t])) ** 2); e_h.append((y[t] - y[:tr].mean()) ** 2)
        oos[f"{a}_{h}"] = 1 - np.sum(e_m) / np.sum(e_h)

# ---------- 4. Volatility forecasting: does Panic add info beyond trailing RV? ----------
volreg = {}
for a in ASSETS:
    d = df[[f"{a}_frv21", f"{a}_rv21", "C"]].dropna()
    m0 = nw(d.iloc[:, 0], d[[f"{a}_rv21"]], 21)
    m1 = nw(d.iloc[:, 0], d[[f"{a}_rv21", "C"]], 21)
    pred = m1.predict(sm.add_constant(pd.DataFrame({f"{a}_rv21": [now[f"{a}_rv21"]], "C": [now.C]}), has_constant="add"))
    volreg[a] = dict(r2_rv=m0.rsquared, r2_rv_C=m1.rsquared, bC=m1.params.C, tC=m1.tvalues.C, fwd_rv_now=float(pred.iloc[0]))

# ---------- 5. Drawdown risk ----------
dd = {}
for a in ASSETS:
    for h in [21, 63]:
        d = df[[f"{a}_mdd{h}", "pct"]].dropna()
        hi, al = d[d.pct >= 0.9].iloc[:, 0], d.iloc[:, 0]
        dd[f"{a}_{h}"] = {f"P<-{k}%": (round((hi < -k / 100).mean(), 3), round((al < -k / 100).mean(), 3)) for k in [5, 10, 20]}

# ---------- 6. Regime duration (episodes >=90th pct until <50th) ----------
eps, in_ep, st = [], False, None
for t, v in df.pct.items():
    if not in_ep and v >= 0.9: in_ep, st = True, t
    elif in_ep and v < 0.5: eps.append((st, t, df.index.get_loc(t) - df.index.get_loc(st))); in_ep = False
cur_ep = (st, None, len(df) - df.index.get_loc(st)) if in_ep else None
lens = np.array([e[2] for e in eps])
age = cur_ep[2] if cur_ep else 0
surv = {k: float(np.mean(lens[lens >= age] >= age + k)) if np.any(lens >= age) else None for k in [10, 21, 63, 126]}

# ---------- 7. 21-day state transition matrix (quintiles of PIT pct) ----------
q = pd.cut(df.pct, [0, .2, .4, .6, .8, 1.0001], labels=["Q1", "Q2", "Q3", "Q4", "Q5"], right=False)
tm = pd.crosstab(q, q.shift(-21), normalize="index").round(3)

# ---------- 8. Nearest-neighbour analogs (non-overlapping) ----------
feat = ["pct", "dC20", "elev63", "z_VIX", "z_HYG", "z_MOVE", "z_SKEW"]
F = df[feat].dropna(); hist = F.iloc[:-252]
mu, sd = hist.mean(), hist.std()
dist = (((hist - mu) / sd - (F.iloc[-1] - mu) / sd) ** 2).sum(axis=1).pow(.5).sort_values()
picks = []
for t in dist.index:
    if all(abs((t - p).days) > 90 for p in picks): picks.append(t)
    if len(picks) == 12: break
analogs = []
for t in sorted(picks):
    r = df.loc[t]
    analogs.append(dict(date=str(t.date()), dist=round(dist[t], 2), pct=round(r.pct, 3),
                        **{f"{a}_{h}": round(r[f"{a}_f{h}"], 4) for a in ASSETS for h in [21, 63, 126, 252]},
                        **{f"{a}_mdd63": round(r[f"{a}_mdd63"], 4) for a in ASSETS}))
an = pd.DataFrame(analogs)

# ---------- 9. Markov switching (2-state variance) on SPY daily returns: filtered prob now ----------
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
spy_r = (lp.SPY.diff().dropna() * 100).iloc[-252 * 8:]
ms = MarkovRegression(spy_r, k_regimes=2, switching_variance=True).fit(disp=False)
hv = int(np.argmax([ms.params[f"sigma2[{i}]"] for i in range(2)]))
ms_now = dict(p_highvol=float(ms.filtered_marginal_probabilities[hv].iloc[-1]),
              sig_lo=float(np.sqrt(ms.params[f"sigma2[{1-hv}]"] * 252)), sig_hi=float(np.sqrt(ms.params[f"sigma2[{hv}]"] * 252)),
              exp_dur_hi=float(1 / (1 - ms.regime_transition[hv, hv, 0])))

# ---------- 10. Simple timing rule: long only when PIT pct >= 0.9 vs buy&hold vs inverse ----------
strat = {}
for a in ASSETS:
    r1 = lp[a].diff().shift(-1).reindex(df.index)
    for name, mask in {"BH": df.pct >= 0, "pct>=90": df.pct >= .9, "pct<90": df.pct < .9, "pct>=80": df.pct >= .8}.items():
        rr = r1.where(mask, 0).dropna()
        strat[f"{a}_{name}"] = dict(cagr=float(np.exp(rr.sum() * 252 / len(rr)) - 1), vol=float(rr.std() * np.sqrt(252)),
                                     sharpe=float(rr.mean() / rr.std() * np.sqrt(252)), exposure=float(mask.mean()))

out = dict(state=state, cond={a: {str(h): v for h, v in d.items()} for a, d in cond.items()}, placebo=placebo, preg=preg,
           oos=oos, volreg=volreg, dd=dd, episodes=[(str(a.date()), str(b.date()), int(c)) for a, b, c in eps],
           cur_ep=(str(cur_ep[0].date()), cur_ep[2]) if cur_ep else None, surv=surv, tm=tm.to_dict(),
           analogs=analogs, analog_summary=an.drop(columns=["date"]).agg(["mean", "median"]).to_dict(),
           analog_hit={c: float((an[c] > 0).mean()) for c in an.columns if "_" in c and "mdd" not in c},
           ms=ms_now, strat=strat, n_obs=len(df), start=str(df.index[0].date()))
json.dump(out, open("/tmp/quant/results.json", "w"), default=float, indent=1)
df.to_pickle("/tmp/quant/df.pkl")
print("done", len(df), df.index[0].date(), df.index[-1].date())
