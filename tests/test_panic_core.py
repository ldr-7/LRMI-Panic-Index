import warnings

import numpy as np
import pandas as pd
import pytest

import panic_core as pc

SESSIONS = pc.nyse_sessions("2023-01-01", "2026-12-08")
THANKSGIVING = pd.Timestamp("2026-11-26")


def synthetic(seed=0, sessions=SESSIONS):
    rng = np.random.default_rng(seed)
    n = len(sessions)
    walk = lambda s0, vol: s0 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    return pd.DataFrame({
        "VIX": 15 + 5 * np.abs(np.sin(np.arange(n) / 40)) + rng.normal(0, 1, n),
        "TLT": walk(100, 0.01),
        "HYG": walk(80, 0.004),
        "SKEW": 130 + rng.normal(0, 5, n),
    }, index=sessions)


def quiet_build(raw, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", pc.PanicDataWarning)
        return pc.build(raw, sessions=SESSIONS, **kw)


def test_calendar_excludes_holidays():
    assert THANKSGIVING not in SESSIONS
    for d in ["2026-05-25", "2026-09-07", "2026-07-03", "2026-12-25"]:
        assert pd.Timestamp(d) not in SESSIONS
    assert pd.Timestamp("2026-11-27") in SESSIONS


def test_holiday_print_is_dropped_and_changes_nothing():
    raw = synthetic()
    base, _ = quiet_build(raw)
    holiday = pd.DataFrame({"VIX": [26.8], "TLT": [np.nan], "HYG": [np.nan], "SKEW": [np.nan]}, index=[THANKSGIVING])
    with_holiday = pd.concat([raw, holiday]).sort_index()
    with pytest.warns(pc.PanicDataWarning, match="outside NYSE sessions"):
        out, rep = pc.build(with_holiday, sessions=SESSIONS)
    assert THANKSGIVING not in out.index
    assert rep.off_session_rows["VIX"] == [THANKSGIVING]
    pd.testing.assert_frame_equal(out, base)


def test_missing_input_flags_session_instead_of_partial_average():
    raw = synthetic()
    day = SESSIONS[-10]
    raw.loc[day, "HYG"] = np.nan
    with pytest.warns(pc.PanicDataWarning, match="HYG: missing on 1"):
        out, rep = pc.build(raw, sessions=SESSIONS)
    assert out.loc[day, "missing_input"]
    assert np.isnan(out.loc[day, "composite"]) and np.isnan(out.loc[day, "percentile"])
    assert rep.missing_sessions["HYG"] == [day]
    assert out["composite"].iloc[-9:].notna().all()


def test_every_valid_composite_uses_all_four_inputs():
    raw = synthetic()
    rng = np.random.default_rng(1)
    for col in pc.RAW_INPUTS:
        raw.loc[raw.index[rng.choice(np.arange(300, len(raw)), 15, replace=False)], col] = np.nan
    out, _ = quiet_build(raw)
    valid = out["composite"].notna()
    assert out.loc[valid, [f"z_{c}" for c in pc.SPEC["components"]]].notna().all().all()
    assert not (valid & out["missing_input"]).any()


def test_single_tlt_gap_does_not_blank_bond_vol():
    raw = synthetic()
    gap = SESSIONS[-30]
    raw.loc[gap, "TLT"] = np.nan
    out, rep = quiet_build(raw)
    after = out.loc[gap:].iloc[1:]
    assert after["comp_MOVE"].notna().all()
    assert rep.bond_vol_blank == []
    assert out.loc[gap, "missing_input"]
    assert after["composite"].notna().all()


def test_longer_tlt_gap_warns_about_blank_bond_vol():
    raw = synthetic()
    raw.loc[SESSIONS[-40:-37], "TLT"] = np.nan
    with pytest.warns(pc.PanicDataWarning, match="Bond vol .* blank"):
        out, rep = pc.build(raw, sessions=SESSIONS)
    assert len(rep.bond_vol_blank) > 0
    assert out.loc[rep.bond_vol_blank, "composite"].isna().all()


def test_no_lookahead_truncation_invariance():
    raw = synthetic(seed=3)
    full, _ = quiet_build(raw)
    rng = np.random.default_rng(4)
    for d in rng.choice(SESSIONS[400:], 25, replace=False):
        part, _ = quiet_build(raw.loc[:d])
        part = part.loc[:d]
        for col in ["comp_MOVE", "z_VIX", "z_MOVE", "z_HYG", "z_SKEW", "composite", "percentile"]:
            a, b = part.loc[d, col], full.loc[d, col]
            assert (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-12, (d, col, a, b)


def test_percentile_is_expanding_rank_of_valid_history():
    raw = synthetic(seed=5)
    out, _ = quiet_build(raw)
    p = out["percentile"].dropna()
    assert ((p > 0) & (p <= 1)).all()
    assert out["composite"].dropna().index.get_loc(p.index[0]) == pc.SPEC["pct_min_periods"] - 1
    d = p.index[-1]
    hist = out["composite"].loc[:d].dropna()
    assert p.loc[d] == pytest.approx((hist.rank(pct=True)).iloc[-1])


def test_parse_cboe_csv_both_layouts():
    vix = pc.parse_cboe_csv("DATE,OPEN,HIGH,LOW,CLOSE\n11/25/2026,27,29,26,28.29\n11/27/2026,24,25,23,23.76\n", "VIX")
    skew = pc.parse_cboe_csv("DATE,SKEW\n11/25/2026,142.06\n", "SKEW")
    assert vix.loc["2026-11-27"] == 23.76 and skew.iloc[0] == 142.06


def test_live_fetch_requests_dividend_adjusted_prices(monkeypatch):
    import yfinance as yf
    seen = {}

    def fake_download(ticker, **kw):
        seen.update(kw)
        return pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.to_datetime(["2026-12-07", "2026-12-08"]))

    monkeypatch.setattr(yf, "download", fake_download)
    pc.fetch_etf_adjusted("HYG", "2026-12-01", "2026-12-09")
    assert seen["auto_adjust"] is True
