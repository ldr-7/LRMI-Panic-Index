#!/usr/bin/env python3
"""Real Phase 2 run: the frozen spec (PHASE2_SPEC.md, commit 4798d43) applied to the real Panic percentile.

Outputs: output/real_results.csv (one row per test) and output/REAL_RESULTS.md (table and verdict inputs).
"""
import pathlib
import time

import numpy as np
import pandas as pd

import phase2_lib as L

OUT = pathlib.Path(__file__).resolve().parent / "output"
B_BOOT = 5000
SEED = 20261209


def b0_skill(prep_p, res_v0, base):
    """Skill of M (B3 + P) against B0 (TLT RV only) on M's out-of-sample dates."""
    x = base["TLTRV"][:, None]
    if prep_p["fam"] == "P3":
        x = np.log(np.maximum(x, L.RV_FLOOR))
    spl = prep_p["spl"]["V0"]
    fb0 = np.concatenate([L.fit_predict(prep_p["fam"], prep_p["q"], x[tr], prep_p["y"][tr], x[te]) for tr, te in spl])
    lb0 = L.loss(prep_p["fam"], prep_p["q"], prep_p["y"][res_v0["ii"]], fb0)
    return L.skill(lb0, res_v0["lm"])


def b3_vs_unconditional(prep_p, res_v0):
    """Skill of B3 against the training window's unconditional quantile (P1) or mean (P2; log RV for P3)."""
    fam, q, y = prep_p["fam"], prep_p["q"], prep_p["y"]
    fu = []
    for tr, te in prep_p["spl"]["V0"]:
        yt = y[tr]
        c = (np.quantile(yt, q) if fam == "P1" else
             np.log(np.maximum(yt, L.RV_FLOOR)).mean() if fam == "P3" else yt.mean())
        fu.append(np.full(len(te), c))
    lu = L.loss(fam, q, y[res_v0["ii"]], np.concatenate(fu))
    return L.skill(lu, res_v0["lb"])


def qlike_skill(p, r0):
    y2 = np.maximum(p["y"][r0["ii"]], L.RV_FLOOR) ** 2
    ql = lambda f: y2 / np.exp(2 * f) - np.log(y2 / np.exp(2 * f)) - 1
    return L.skill(ql(r0["fb"]), ql(r0["fm"]))


def main():
    t0 = time.time()
    base = L.load_base()
    sig = base["P"]
    prep = L.prepare(base, lag=1)
    bench = L.benchmark_forecasts(prep)
    res = L.candidate_losses(prep, bench, sig)
    null = np.load(OUT / "null_skills.npy")
    df = L.evaluate(res, sig, null, B_BOOT, np.random.default_rng(SEED), primary=L.PRIMARY)

    prep0 = L.prepare(base, lag=0)
    res0 = L.candidate_losses(prep0, L.benchmark_forecasts(prep0, ("V0",)), sig, ("V0",))

    extra = []
    for name, (fam, a, h, q) in zip(L.TEST_NAMES, L.TESTS):
        r0 = res[(name, "V0")]
        row = dict(test=name, skill_vs_B0=b0_skill(prep[name], r0, base),
                   b3_vs_uncond=b3_vs_unconditional(prep[name], r0),
                   skill_same_close=L.skill(res0[(name, "V0")]["lb"], res0[(name, "V0")]["lm"]),
                   n_oos=len(r0["ii"]), cw_t=np.nan, cw_p=np.nan, skill_qlike=np.nan)
        if fam in ("P2", "P3"):
            row["cw_t"], row["cw_p"] = L.clark_west(r0["lb"], r0["lm"], r0["fb"], r0["fm"], h)
        if fam == "P3":
            row["skill_qlike"] = qlike_skill(prep[name], r0)
        extra.append(row)
    df = df.merge(pd.DataFrame(extra), on="test")
    for k in ("ci_block", "ci_episode"):
        df[f"{k}_lo"] = df[k].str[0]; df[f"{k}_hi"] = df[k].str[1]
    df = df.drop(columns=["ci_block", "ci_episode"])
    df.to_csv(OUT / "real_results.csv", index=False)
    print(f"done in {time.time() - t0:.0f}s")

    pd.set_option("display.width", 250)
    cols = ["test", "role", "skill", "ci_block_lo", "ci_block_hi", "ci_episode_lo", "ci_episode_hi", "p_null", "p_holm",
            "skill_V1", "skill_V2", "skill_V3", "skill_vs_B0", "b3_vs_uncond", "skill_same_close", "cw_p", "skill_qlike", "n_ep", "mde",
            "c1_effect", "c2_holm", "c3_ci", "c4_variants", "c5_episodes", "pass", "underpowered"]
    print(df[cols].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
