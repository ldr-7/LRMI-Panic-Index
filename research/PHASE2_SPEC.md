# Phase 2 test specification: Panic Index

Status: **DRAFT, awaiting approval. No Phase 2 test has been run.**
Snapshot: `research/data/*_20261208.*` (last session 2026-12-08). All code runs from the snapshot.

## 1. Frozen primary index (spec P0)

Defined in `panic_core.py` (`SPEC`) and covered by `tests/test_panic_core.py`.

| Item | Value |
|---|---|
| Calendar | NYSE sessions (`pandas_market_calendars`), 2006-01-03 to 2026-12-08. Off-session prints dropped |
| VIX, SKEW | Cboe official history files |
| TLT, HYG | Yahoo dividend-adjusted closes (verified equal to `adj_close` to within 2e-6) |
| Components | VIX; 20-session realized vol of TLT log returns, needing 18 of 20 returns; −HYG; SKEW |
| Z-score | 252-session rolling, minimum 60 obs, clipped to ±3 |
| Composite | Equal-weight mean, computed only when all 4 z-scores exist; otherwise the session is flagged missing |
| Signal | Expanding percentile of the composite, minimum 252 valid obs. First value 2008-07-02 |

Every other window, clip, threshold, input or data source is a **variant** (section 8) and is counted in the variant registry.

## 2. Timing

- The signal is known after the 4:15pm ET Cboe settlement on session t.
- **Primary entry: close of session t+1.** Forward windows run from close t+1 to close t+1+h.
- Same-close entry (close t) is a sensitivity check only.

## 3. Targets

Asset returns use daily log returns of dividend-adjusted closes. In the definitions below, e = t+1 is the entry session.

| Code | Target | Horizons h (sessions) |
|---|---|---|
| R | Forward log return log(P[e+h] / P[e]) | 5, 21, 63 |
| DD | Forward max drawdown min over k = 1..h of P[e+k] / P[e] − 1 | 21, 63 |
| RV | Forward realized vol sqrt(252 · mean of r² over e+1..e+h) | 21, 63 |

Assets: SPY, QQQ, IWM.

## 4. Features and models

All features are known at close t.
- **VIX**: VIX at close t (Cboe).
- **RV1, RV5, RV22**: realized vol of the target asset over the last 1, 5 and 22 sessions. RV1 = |r_t|·√252; RVn = sqrt(252 · mean of the last n squared returns).
- **TLTRV**: 20-session realized vol of TLT. This is the index's own bond-vol component.
- **P**: Panic percentile p_t.

Standardization uses training-window statistics only.

| Model | Features |
|---|---|
| B0 | TLTRV |
| B1 | VIX |
| B2 | RV1, RV5, RV22 |
| **B3 (primary benchmark)** | VIX, RV1, RV5, RV22 |
| M (candidate) | B3 + P |

Model families are fixed in advance, with no tuning:
- **R**: linear quantile regression at τ = 0.05 and 0.10, scored by pinball loss.
- **DD**: OLS, scored by squared error.
- **RV**: OLS on log RV with log-transformed vol features (HAR-log), scored by squared error of log RV. QLIKE is reported as a secondary score.

## 5. Primary tests (30)

| Family | Assets × horizons × quantiles | Count |
|---|---|---|
| P1 Tail quantiles of R | 3 × {5, 21, 63} × {0.05, 0.10} | 18 |
| P2 Max drawdown DD | 3 × {21, 63} | 6 |
| P3 Realized vol RV | 3 × {21, 63} | 6 |

Effect size: **skill = 1 − mean loss(M) / mean loss(B3)** on out-of-sample dates, in %. Also reported: skill of M against B0, and skill of each benchmark against an unconditional model (historical quantile or mean of the training window).

## 6. Out-of-sample protocol

- **Walk-forward with an expanding window, refit annually** at the first session of each year.
- **Evaluation dates**: 2013-01-02 onward. The last usable date is 2026-12-08 minus (h+1) sessions.
- **Purge and embargo**: a training sample t is used for refit date R only if t+1+h ≤ R − 5 sessions. In other words, its target window ends at least 5 sessions before the refit date.
- **Sample variants.** All four share the same evaluation window, so results are comparable:

| Variant | Training | Evaluation |
|---|---|---|
| V0 base | from 2008-07-02 | 2013+ |
| V1 no early history | from 2011-07-01, dropping the first 3 years of percentile history | 2013+ |
| V2 no crises | drops calendar years 2008 and 2020 | drops 2020; purge h sessions at each boundary |
| V3 | V1 and V2 combined | as V2 |

Completed stress episodes in the 2013+ evaluation window: 10 (9 without 2020). An episode starts when the percentile crosses 90 and ends when it falls below 50.

## 7. Inference and pass/fail rules

**Loss differential**: d_t = loss(B3)_t − loss(M)_t on out-of-sample dates.

**Bootstraps:**
- **Block bootstrap (primary)**: moving blocks of length max(21, 2h) sessions (42 for h = 5 and 21; 126 for h = 63), 5,000 resamples. Gives a 95% percentile CI for skill, plus a one-sided p-value from the recentred distribution of mean d.
- **Episode bootstrap**: split the evaluation dates into stress segments (episode start to episode end + h) and calm segments, then resample segments with replacement within each type. 5,000 resamples, 95% CI for skill.

**Multiple testing**: Holm–Bonferroni across the 30 primary tests, family-wise error rate 5%.

**Minimum detectable effect**: MDE = (z at 1 − 0.05/30 + z at 0.80) × bootstrap SE of skill. This is the smallest skill the test could detect with 80% power.

**Episode counts**: for each test, report N_ep (completed episodes overlapping its evaluation dates) and N_eff (out-of-sample dates / h).

**Minimum meaningful skill**: 1% for P1 pinball loss, 2% for P2 MSE, 2% for P3 log-RV MSE.

A primary test **PASSES** only if all of the following hold:
1. Skill in V0 ≥ the minimum meaningful skill.
2. Holm-adjusted block-bootstrap p < 0.05.
3. The 95% CI lower bound is > 0 under **both** the block and the episode bootstrap.
4. Skill is > 0 in all four sample variants V0–V3.
5. N_ep ≥ 8.
6. All of the above hold with next-close entry.

Otherwise the test **FAILS**. A failure is labelled **"FAIL (underpowered)"** when the block CI lower bound is ≤ 0 but its upper bound is ≥ the minimum meaningful skill, meaning the data cannot rule out a useful effect.

## 8. Exploratory tests

Exploratory results are reported with raw p-values and Benjamini–Hochberg q-values (FDR 10%) across all exploratory tests and variants. **None of them can change the verdict on their own.**

| Code | Test | Definition (past data only) |
|---|---|---|
| E1a | Rising vs falling stress | When p_t ≥ 0.90: rising if C_t − C_{t−5} > 0, otherwise falling. Compare cell outcomes; add interaction P × rising to the M models |
| E1b | Re-entry signal | Event = first session with p_t < 0.90 after at least 5 of the prior 10 sessions were ≥ 0.90. Forward R, DD and RV versus all dates and versus 1,000 random-date placebos matched by calendar month |
| E2 | Trend interaction | Trend = SPY close vs its 200-session SMA through t. Interaction P × (below SMA) in the M models; 2×2 cell table |
| E3 | Leave-one-out and singletons | 4 composites each dropping one component, and 4 single-component signals, each re-percentiled, run through all 30 primary tests (240 variants) |
| E4a | IWM − SPY | Forward log-return spread, h = 21, 63. P1-style tail quantiles and mean (OLS) |
| E4b | HYG − β·IEI | β_t = OLS slope of HYG on IEI daily log returns over sessions t−252..t−1 (minimum 126), clipped to [0, 1.5] and held fixed from entry. Hedged log return, h = 21, 63. **This is a constructed spread, not a published series** |
| E4c | Baa − 10Y (FRED BAA10Y) | Change in basis points from session e to e+h, h = 21, 63, taking the last FRED value on or before each session. **Investment grade (Moody's Baa); not a high-yield substitute.** The benchmark uses VIX plus the 1/5/22-session realized vol of daily BAA10Y changes |
| E5 | Design variants | z-window 126 / 504; clip 2 / none; TLT vol window 10 / 60; percentile minimum 504; **MOVE (Yahoo ^MOVE, unverified) in place of TLT RV**; raw composite C in place of the percentile; same-close entry; Yahoo VIX/SKEW in place of Cboe (reported as "Cboe vs Yahoo"); cell thresholds 80 / 95 |
| E6 | Descriptive tables | Conditional cell tables (p ≥ 90, p ≥ 95) with episode counts, with and without 2008/2020 and the first 3 years. Not tests |

**Dropped:**
- HY OAS. FRED serves only data from 2023-12-11, and full history was not supplied.

**Data notes:**
- MOVE: Yahoo is the only source (91 missing sessions, mostly 2013–2014; no official cross-check). It is labelled "unverified" wherever used.
- BAA10Y is missing on 42 NYSE sessions (bond-market holidays).

## 9. Output

One table, one row per test:

| Test | Target | Effect (skill %) | 95% CI block | 95% CI episode | N_ep | N_eff | vs B3 | vs B0 | MDE | p raw | p adj | V0–V3 signs | PASS/FAIL |

Then a plain verdict, using this decision mapping:
- **Any P1 or P2 test passes** for an asset: the index earns a role in tail-risk sizing for that asset. The verdict states the model-implied 5% quantile and drawdown today versus B3.
- **Only P3 passes**: the index improves volatility forecasts. Any trading implication needs the exploratory implied-vs-forecast comparison and is labelled exploratory.
- **Nothing passes**: no decision changes. The index stays descriptive.
