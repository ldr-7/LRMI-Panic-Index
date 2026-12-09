import numpy as np
import pandas as pd
import pytest

import research.phase2_lib as L


def test_targets_use_entry_close_t_plus_1():
    r = np.array([np.nan, 0.01, -0.02, 0.03, -0.01, 0.02, 0.0])
    t = L.targets(r, h=2, lag=1)
    # signal at t=0 -> entry close 1 -> window returns r[2], r[3]
    assert t["R"][0] == pytest.approx(-0.02 + 0.03)
    assert t["RV"][0] == pytest.approx(np.sqrt(252 * (0.02 ** 2 + 0.03 ** 2) / 2))
    assert t["DD"][0] == pytest.approx(np.exp(-0.02) - 1)
    assert np.isnan(t["R"][len(r) - 3])


def test_same_close_entry_shifts_window():
    r = np.array([np.nan, 0.01, -0.02, 0.03])
    assert L.targets(r, h=1, lag=0)["R"][0] == pytest.approx(0.01)


def test_splits_purge_and_embargo():
    sess = L.pc.nyse_sessions("2011-01-03", "2015-12-31")
    base = dict(sessions=sess)
    valid = np.ones(len(sess), bool)
    for h in (5, 63):
        for tr, te in L.splits(base, h, "V0", valid):
            R = te[0]
            assert tr.max() + 1 + h <= R - L.EMBARGO
            assert sess[te[0]].year == sess[te[-1]].year


def test_crisis_exclusion_drops_2020_windows():
    sess = L.pc.nyse_sessions("2017-01-03", "2022-12-30")
    valid = np.ones(len(sess), bool)
    h = 21
    for tr, te in L.splits(dict(sessions=sess), h, "V2", valid):
        for idx in (tr, te):
            win_end = np.minimum(idx + 1 + h, len(sess) - 1)
            assert not (sess[idx].year == 2020).any()
            assert not (sess[win_end].year == 2020).any()


def test_holm_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    assert np.allclose(L.holm(p), [0.03, 0.06, 0.06, 0.02])


def test_block_bootstrap_centred_on_point_estimate():
    rng = np.random.default_rng(0)
    lb = rng.exponential(1, 2000); lm = lb * 0.95
    bb = L.block_boot(lb, lm, 42, 500, rng)
    assert np.allclose(bb, 0.05)


def test_aaft_keeps_marginal_values():
    rng = np.random.default_rng(1)
    e = np.cumsum(rng.normal(size=1000)) * 0.01
    s = L.aaft(e, rng)
    assert np.allclose(np.sort(s), np.sort(e))
