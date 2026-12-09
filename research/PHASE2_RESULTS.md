# Phase 2 results: Panic Index

Run 2026-12-09 on the frozen spec (`PHASE2_SPEC.md`, frozen at commit 4798d43 before any real result was computed).
Code: `phase2_run.py` (primary and demoted tests), `phase2_explore.py` (section 8). Raw outputs: `output/real_results.csv`,
`output/explore_*.csv`. Evaluation 2013-01-02 to 2026-12-08 is **previously examined data**, not a clean holdout.

## Verdict

**The Panic Index adds no forecasting value over VIX plus trailing realized vol.** All 3 primary tests fail. In every
case, adding the index to the benchmark made the out-of-sample 21-session volatility forecast *worse*. Nothing in the
27 demoted tests or the exploratory battery holds up either.

Decision (rule fixed in spec section 9):

| Asset | Primary result | Decision |
|---|---|---|
| SPY | Fail, labelled underpowered (skill −1.0%, CI −5.7% to +2.4%) | **Display as context, claim no edge** |
| QQQ | Fail, labelled underpowered (skill −2.0%, CI −8.4% to +2.5%) | **Display as context, claim no edge** |
| IWM | Clear fail (skill −4.9%, CI −10.2% to −1.1%, entirely below zero) | **Drop from risk decisions** |

The "underpowered" label for SPY and QQQ follows the rule mechanically: the block CI reaches the 2% threshold.
Both point estimates are negative and the null-bootstrap p-values are 0.70 and 0.90, so there is no evidence of an edge. The data
just cannot rule out a small one.

## Primary tests (P3: log realized vol over the next 21 sessions, next-close entry)

Skill = 1 − loss(B3 + index) / loss(B3), where B3 = VIX + 1/5/22-session realized vol. Positive means the index helps.

| Test | Skill V0 | 95% CI block | 95% CI episode | N_ep | MDE | p null | p Holm (3) | V1 / V2 / V3 skill | vs TLT RV alone (B0) | Same-close skill | Result |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY h21 | −0.95% | −5.66 to +2.42% | −6.05 to +3.58% | 11 | 6.1% | 0.704 | 1.000 | −7.1 / +0.4 / −9.5% | +37.7% | −0.6% | FAIL (underpowered) |
| QQQ h21 | −1.99% | −8.41 to +2.54% | −10.82 to +4.56% | 11 | 8.3% | 0.904 | 1.000 | −9.8 / −1.9 / −11.8% | +35.9% | −1.7% | FAIL (underpowered) |
| IWM h21 | −4.85% | −10.18 to −1.10% | −12.20 to −0.40% | 11 | 6.9% | 0.990 | 1.000 | −6.0 / −4.7 / −7.6% | +36.2% | −4.8% | FAIL |

Criteria met: effect ≥ 2%, 0 of 3; Holm p < 0.05, 0 of 3; both CIs > 0, 0 of 3; positive in V0–V3, 0 of 3; N_ep ≥ 8, 3 of 3.

**Sanity checks (the harness works):**
- B3 beats an unconditional forecast by 42–52% on these targets.
- The same pipeline detected planted effects in the power check (section 7d of the spec).
- The large skill against TLT RV alone (B0) only shows that B0 is a weak benchmark. Nearly all of it comes from VIX and trailing realized vol.

**Robustness:**
- Dropping the first 3 years of percentile history (V1) makes all three worse.
- Dropping 2008/2020 (V2) leaves SPY at +0.4%, below the threshold and the only positive variant.
- Same-close entry changes little.

**Secondary metrics (not part of the pass rule, no null distribution):**
- QLIKE skill is +5.4% (SPY), +4.0% (QQQ) and −1.5% (IWM). QLIKE penalizes under-forecasting vol more heavily. This hints the index may help in high-vol periods while hurting in calm ones, but it is unvalidated and cannot change the verdict.
- Clark–West p-values are 0.078, 0.136 and 0.853.

## Demoted tests (27; reported, never PASS)

- Every one of the 27 has negative V0 skill, between −0.3% and −9.9%.
- The smallest BH q-value is 0.9975.
- Tail quantiles (P1), drawdown (P2) and 63-session vol all lose to B3, so there is nothing to monitor.

## Exploratory tests (spec section 8)

- **E3, components:** none of the 8 leave-one-out or single-component signals helps on the primary targets. The best is SPY h21 with SKEW dropped, at +1.0%. Across 240 test-signal pairs, none has positive skill in all four variants with a block CI above zero.
- **E5, design variants:** z-window 126/504, clip 2/none, TLT vol 10/60, percentile minimum 504, Yahoo MOVE (unverified) for TLT RV, Yahoo VIX/SKEW and the raw composite. Every variant has negative skill on all three primary targets. The best single result anywhere is the raw composite on QQQ h63 tail quantile q0.05 (+2.8%), which turns negative in V1 and V3 and has a CI starting at −6.2%.
- **E1a, rising vs falling stress:** adding P × rising makes every test worse.
- **E2, trend:** adding P × below the SPY 200-day SMA makes every test worse. The smallest BH q is 0.23.
- **E4, other targets:**
  - IWM−SPY: negative skill at every horizon.
  - HYG−β·IEI (constructed spread): negative except h63 q0.05 at +0.3%, CI −3.9% to +4.7%.
  - BAA10Y change (investment grade): strongly negative.
  - Nothing survives BH; the smallest q is 0.98.
- **E1b, re-entry after stress:**
  - 34 events, heavily clustered in 2008, 2015 and 2022, so effective N is closer to a dozen episodes.
  - Versus month-matched placebos, the following weeks show higher realized vol (about 0.24–0.32 vs 0.15–0.22) and deeper drawdowns (p 0.002–0.07).
  - Placebo p-values treat clustered events as independent and are too small.
  - This only says stress persists, which VIX already shows; it does not test incremental value.
- **E6, descriptive cells (not tests):**
  - On days at or above the 90th percentile, forward 21-session realized vol is roughly 1.5–2× normal and drawdowns 1.4–2× deeper, depending on the sample.
  - Forward returns are lower on the full sample but *higher* than average in 2013+ (SPY 21-day +2.1% vs +1.1%).
  - The index does identify high-vol regimes. VIX and trailing realized vol identify them at least as well.

## What remains

- **Forward log** (`forward_log.py`, first row 2026-12-08): the only clean out-of-sample evidence. Rows are scored only after their windows complete.
- **Multiple comparisons:** `variants_registry.csv` counts the comparisons. This run added 20 signals × 30 tests plus 14 target tests.
