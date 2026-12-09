# Phase 2 test specification: Panic Index

Status: **Approved 2026-12-09 with additions (sections 7–7c, 9, 10). Size and power checks run (section 7d). Primary set reduced to the 3 P3 h21 tests and P1 set to monitoring only, both approved by the user 2026-12-09 before any real result was computed. This version is frozen for the real run. Real run completed 2026-12-09: see `PHASE2_RESULTS.md`.**
Snapshot: `research/data/*_20261208.*` (last session 2026-12-08). All code runs from the snapshot.
Harness: `research/phase2_lib.py`. Simulations: `research/phase2_sim.py`. Tests: `tests/test_phase2_lib.py`.

Thresholds and primary tests are frozen. They may change only before the real run, and only with the user's approval. Changes made after real results are seen are not allowed.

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
  - Vol features and the target are floored at 0.5% annualized before taking logs; VIX enters as log(VIX/100). The percentile P enters untransformed.
- All features are standardized with the training window's mean and standard deviation. QR is fit with `statsmodels` QuantReg (max 1,000 iterations).
- B3 and M are always scored on identical dates: those where every B3 feature, P and the target exist.

## 5. Primary tests (3) and demoted tests (27)

**Primary (approved 2026-12-09 after the power check, section 7d):** P3 realized vol, h = 21, for SPY, QQQ and IWM. Holm and the MDE use m = 3.

**Demoted to exploratory:** the other 27 of the original 30 tests. They are run with the same models, splits and null bootstrap. They are reported with raw p-values and Benjamini–Hochberg q-values across the 27, never with a PASS label, and cannot change the verdict.

| Family | Assets × horizons × quantiles | Count | Role |
|---|---|---|---|
| P1 Tail quantiles of R | 3 × {5, 21, 63} × {0.05, 0.10} | 18 | demoted |
| P2 Max drawdown DD | 3 × {21, 63} | 6 | demoted |
| P3 Realized vol RV | 3 × {21} | 3 | **primary** |
| P3 Realized vol RV | 3 × {63} | 3 | demoted |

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

Completed stress episodes in the 2013+ evaluation window: 11 (10 without 2020), counted from the signal alone. An episode starts when the percentile crosses 90 and ends when it falls below 50.

**2013–2026 is previously examined data, not a clean holdout.** Before this spec existed, the earlier chat analysis (2026-12-08) looked at forward SPY/QQQ/IWM returns, drawdowns and volatility by percentile bucket over 2008–2026. The index design itself (components, windows, clip) was also chosen by people who had seen this history. Results on 2013–2026 are therefore pseudo-out-of-sample. The only clean holdout is the forward log (section 10), from 2026-12-09 onward.

## 7. Inference and pass/fail rules

**Loss differential**: d_t = loss(B3)_t − loss(M)_t on out-of-sample dates.

### 7a. P-values: null bootstrap that refits everything

**Why the usual tests fail here.** M nests B3: it is B3 plus one regressor. Under the null that P adds nothing, M still estimates a coefficient on P, and that estimation noise makes M's out-of-sample loss slightly *worse* than B3's on average. So the loss differential is centred below zero under the null, and Diebold–Mariano-type t-tests on d_t are badly undersized (Clark and McCracken 2001).
- Clark and West (2007) fix this for squared error by adding back (f_B − f_M)², the expected penalty from the extra parameter.
- That correction is derived for squared error. There is no established equivalent for pinball loss, so applying CW to the quantile family would be improper.
- Overlapping h-day targets also make d_t strongly autocorrelated.

**Method (all three families).**
- Under H0, P is independent of the targets given the B3 features.
- Generate B = 1,999 surrogate signals that satisfy H0 but keep P's persistence and its correlation with VIX: S = a + b·VIX_t + e*_t.
  - a and b come from regressing P on VIX.
  - e* is an amplitude-adjusted Fourier surrogate (AAFT) of the regression residual, which keeps its autocorrelation and its marginal values but scrambles its timing.
- Run the **entire** V0 walk-forward for each surrogate: same splits, annual refits, standardization and targets. Record its skill.
- p_j = (1 + #{null skill_j ≥ observed skill_j}) / (B + 1), one-sided.

**Why this is valid.**
- The null distribution contains exactly the effects that break analytic tests: estimation noise in the nested coefficient, recursive refits, and the overlap and heteroskedasticity of the real targets, which are reused unchanged.
- The surrogate keeps P's serial dependence, so the null skill has the right dispersion.
- With B = 1,999 the smallest attainable p is 0.0005, below the strictest Holm threshold 0.05/30 = 0.00167.

**Stated assumptions.**
- Surrogates match P's correlation with VIX (0.43 vs 0.42) and its autocorrelation at lags 1–21, but are more persistent at lag 63 (0.41 vs 0.31). See `output/surrogate_diagnostics.csv`.
- A surrogate is a linear function of VIX plus noise. If the real P helps only because it is a nonlinear function of VIX, that counts as "P adds something", and the index gets credit for it.

**Cross-check, reported but not part of the pass rule**: Clark–West with Newey–West HAC (lag h) for the squared-error families P2 and P3.

**Multiple testing**: Holm–Bonferroni across the 3 primary null-bootstrap p-values, family-wise error rate 5%. (The original design used 30; the null distribution was computed for all 30 and is reused.)

### 7b. Confidence intervals

These hold the fitted forecasts fixed and measure the sampling variability of the out-of-sample loss difference. They are stability conditions, not the significance test.
- **Block bootstrap**: moving circular blocks of length max(21, 2h) sessions (42 for h = 5 and 21; 126 for h = 63), 5,000 resamples, 95% percentile CI for skill.
- **Episode bootstrap**: split the evaluation dates into stress segments (episode start to episode end + h) and calm segments, then resample segments with replacement within each type. 5,000 resamples, 95% CI.

**Minimum detectable effect**: MDE = (z at 1 − 0.05/m + z at 0.80), with m = 3 for primary tests and 27 for demoted tests, × bootstrap SE of skill. This is the smallest skill the test could detect with 80% power.

**Episode counts**: for each test, report N_ep (completed episodes overlapping its evaluation dates) and N_eff (out-of-sample dates / h).

**Minimum meaningful skill**: 1% for P1 pinball loss, 2% for P2 MSE, 2% for P3 log-RV MSE.

A primary test **PASSES** only if all of the following hold:
1. Skill in V0 ≥ the minimum meaningful skill.
2. Holm-adjusted null-bootstrap p < 0.05 (section 7a).
3. The 95% CI lower bound is > 0 under **both** the block and the episode bootstrap.
4. Skill is > 0 in all four sample variants V0–V3.
5. N_ep ≥ 8.
6. All of the above hold with next-close entry.

Otherwise the test **FAILS**. A failure is labelled **"FAIL (underpowered)"** when the block CI lower bound is ≤ 0 but its upper bound is ≥ the minimum meaningful skill, meaning the data cannot rule out a useful effect.

### 7c. Size and power checks (run before the real tests; never use the real signal's out-of-sample results)

**Size check.**
- Draw R = 200 null signals from a *different* generator than the p-value null: a circular shift of the same VIX residual by a random offset of at least 252 sessions.
- Each is a + b·VIX + shifted residual, so it keeps the exact autocorrelation and correlation with VIX but has no true effect.
- Apply the complete pass rule (all 4 variants, both bootstraps, Holm, episodes), with the episodes defined from the null signal's own expanding percentile.
- Report the false pass rate: the share of replicates where any primary test passes, by family and by criterion.

**Power check.**
- Use a shifted-residual null signal S with standardized residual z.
- Plant a known volatility effect in all three ETFs' real daily returns: r'_u = r_u · exp(κ·z_(u−1) − κ²).
- The signal known at close u−1 scales the next day's volatility. Because z is persistent, it predicts h-day tails, drawdowns and realized vol. The trailing-RV benchmark features absorb part of the effect, as they would in reality.
- κ ∈ {0.1, 0.2, 0.35, 0.5} (one standard deviation of z multiplies daily vol by roughly 1.1–1.3), R = 100 per κ.
- The benchmark is refit on the modified returns, and the full pass rule is applied. Report the pass rate per family and the median skill achieved, so κ can be read in skill units.
- Limitation: power-check p-values use the null distribution computed on unmodified returns.
- Simulations use 999 bootstrap resamples instead of 5,000.

**Shrinking the primary set.** If a family cannot detect an effect at its minimum meaningful skill (pass rate below 50% at the κ whose median skill is at least the threshold), a smaller primary set will be proposed to the user before the real run. The Holm family shrinks with it.

### 7d. Size and power results (2026-12-09; outputs in `research/output/`)

**Size (R = 200):**
- False pass rate is 0/200 overall and in every family.
- Raw null p-values are close to uniform: 4.3% of test-replicates are below 0.05 and 9.3% below 0.10.
- The 30-test rule is conservative, not miscalibrated.

**Power (R = 100 per κ):** pass rate per test. The column in parentheses is the median V0 skill.

| Test group | κ=0.1 | κ=0.2 | κ=0.35 | κ=0.5 |
|---|---|---|---|---|
| P1 h5 (6 tests) | 0.00 (−0.1%) | 0.05 (0.3%) | 0.16 (1.0%) | 0.23 (1.5%) |
| P1 h21 / h63 (12) | 0.00 | 0.00 | ≤0.01 | ≤0.03 |
| P2 h21 (3) | 0.00 | 0.00 | 0.04 (0.1%) | 0.07 (0.7%) |
| P2 h63 (3) | 0.00 | 0.00 | 0.00 | 0.00 |
| P3 h21 (3) | 0.11 (2.0%) | 0.46 (7.6%) | 0.68 (13.9%) | 0.74 (16.2%) |
| P3 h63 (3) | 0.02 | 0.06 (3.8%) | 0.20 (6.7%) | 0.24 (7.7%) |

- The episode criterion (N_ep ≥ 8) failed in about 18% of replicates because surrogate signals had too few episodes. The real signal has 11 completed episodes overlapping the 2013+ evaluation window (signal only, no outcomes used).
- Conditional on N_ep ≥ 8, P3 h21 passes 54% / 83% / 91% at κ = 0.2 / 0.35 / 0.5.

**Applying the shrink rule:**
- P1 is underpowered. Its median skill reaches the 1% threshold only at h5 with κ ≥ 0.35, where the pass rate is 19% (conditional on N_ep ≥ 8). Median MDE is 2.8–10%.
- P2 is underpowered. Its median skill never reaches 2%. Median MDE is 3.2–7.8%.
- P3 h63 is underpowered: 7–24% pass rate at κ where median skill ≥ 2%.
- P3 h21 is adequately powered. It passes 54% at κ = 0.2, rising to 91% at κ = 0.5, conditional on N_ep ≥ 8. QQQ is the weakest asset (13% / 41% at κ = 0.2 / 0.35).

**Primary set (approved by the user 2026-12-09, before the real run):**
- P3 h21 for SPY, QQQ and IWM (3 tests, Holm over 3). Thresholds and other criteria are unchanged.
- Re-scored from the saved simulations: size is 1/200 any-pass; power is 30% / 74% / 82% / 82% any-pass at κ = 0.1 / 0.2 / 0.35 / 0.5.
- All other former primary tests become exploratory.
- Caveat: the power check plants only a volatility mechanism. P1/P2 might detect other mechanisms, but they cannot detect a vol effect even when P3 shows a 14–16% skill.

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

Then a plain verdict.

### Decision rule (fixed before the real run)

| Outcome | Decision |
|---|---|
| A **primary (P3 h21 volatility)** test passes | The index **may inform position size** for that asset through its vol forecast. The verdict states today's M versus B3 forecast |
| Only demoted or exploratory results look strong (including any P1 tail-quantile or P2 drawdown result) | **Monitor, no capital change** (user decision 2026-12-09: P1 is monitoring only) |
| Primary tests fail and are labelled underpowered | **Display as context, claim no edge** |
| Primary tests fail clearly (not underpowered) | **Drop it from risk decisions** |

If outcomes differ across families, the strongest applicable row applies per asset. Exploratory results never override a primary failure.

## 10. Forward log (clean holdout)

`research/forward_log.py append` writes one row per completed NYSE session to `research/forward_log.csv`.
- **Contents**: session, the four raw inputs, composite, percentile, missing flag, B3 and M forecasts for all 30 primary targets (P3 as annualized vol), git commit of the code, data sources, and the logging time.
- **Forecast models**: refit on all samples whose target windows ended at least 5 sessions before the logged session (V0 training rule).
- **Append-only**: rows are never backfilled or revised. A session already logged, or one earlier than the last logged session, is refused.
- **Tamper evidence**: each row stores the SHA-256 of the file before that row was appended, and `forward_log.py verify` checks the whole chain.
- **Use**: forward rows are scored only after their target windows complete. They are the only clean out-of-sample evidence.
