#!/usr/bin/env python3
"""Append-only forward log of the Panic Index and the Phase 2 model forecasts.

  python research/forward_log.py append   # log the latest completed NYSE session from live data
  python research/forward_log.py verify   # check the hash chain of every row

Rules: one row per session, never backfilled, never revised. Each row stores the SHA-256 of the file as it
was before the row was appended, so any edit to an earlier row breaks the chain and `verify` fails.
Forecast models are refit on all samples whose target windows ended at least EMBARGO sessions before the
logged session (variant V0), exactly as in the walk-forward test.
"""
import argparse, csv, datetime as dt, hashlib, io, pathlib, subprocess, sys

import numpy as np
import pandas as pd

import phase2_lib as L

LOG = pathlib.Path(__file__).resolve().parent / "forward_log.csv"
INPUTS = ["VIX", "TLT", "HYG", "SKEW"]


def code_version():
    root = L.ROOT
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "panic_core.py", "research/phase2_lib.py",
                            "research/forward_log.py"], cwd=root, capture_output=True, text=True).stdout.strip()
    return sha + ("+dirty" if dirty else "")


def file_sha(path):
    return hashlib.sha256(path.read_bytes() if path.exists() else b"").hexdigest()


def columns():
    cols = ["logged_utc", "session", "code_version", "data_source", "prev_file_sha256"] + INPUTS
    cols += ["composite", "percentile", "missing_input"]
    for n in L.TEST_NAMES:
        key = n.replace(" ", "_")
        cols += [f"B3__{key}", f"M__{key}"]
    return cols


def live_base():
    end = pd.Timestamp(dt.date.today())
    raw = L.pc.fetch_live(L.pc.SPEC["history_start"], end)
    etf = pd.concat({a: L.pc.fetch_etf_adjusted(a, L.pc.SPEC["history_start"], end) for a in L.ASSETS}, axis=1, sort=True)
    last = min(raw[["TLT", "HYG"]].dropna().index.max(), etf.dropna().index.max())
    sessions = L.pc.nyse_sessions(L.pc.SPEC["history_start"], last)
    return L.base_from_raw(raw, etf, sessions)


def forecasts(base):
    """B3 and M forecasts for every primary test at the last session (P3 reported as annualized vol)."""
    prep = L.prepare(base)
    t = len(base["sessions"]) - 1
    out = {}
    sig = base["P"]
    for name, p in prep.items():
        h, fam, q = p["h"], p["fam"], p["q"]
        key = name.replace(" ", "_")
        trainable = ~np.isnan(sig) & ~np.isnan(p["X"]).any(1) & ~np.isnan(p["y"])
        idx = np.arange(len(sig))
        tr = idx[trainable & (base["sessions"] >= pd.Timestamp(L.VARIANTS["V0"]["train_start"]))
                 & (idx + 1 + h <= t - L.EMBARGO)]
        x_ok = not np.isnan(p["X"][t]).any() and not np.isnan(sig[t])
        for model, X in (("B3", p["X"]), ("M", np.column_stack([p["X"], sig]))):
            if not x_ok:
                out[f"{model}__{key}"] = np.nan
                continue
            f = L.fit_predict(fam, q, X[tr], p["y"][tr], X[[t]])[0]
            out[f"{model}__{key}"] = float(np.exp(f)) if fam == "P3" else float(f)
    return out


def append():
    base = live_base()
    fr = base["frame"]
    session = base["sessions"][-1].date().isoformat()
    if LOG.exists():
        logged = pd.read_csv(LOG, usecols=["session"])["session"].astype(str)
        if session in set(logged):
            sys.exit(f"{session} already logged; the forward log is append-only.")
        if session < logged.max():
            sys.exit(f"{session} is earlier than the last logged session {logged.max()}; refusing to backfill.")
    row = dict(logged_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), session=session,
               code_version=code_version(), data_source="Cboe VIX/SKEW history; Yahoo adjusted TLT/HYG/SPY/QQQ/IWM",
               prev_file_sha256=file_sha(LOG),
               **{k: float(fr[k].iloc[-1]) for k in INPUTS},
               composite=float(fr["composite"].iloc[-1]), percentile=float(fr["percentile"].iloc[-1]),
               missing_input=bool(fr["missing_input"].iloc[-1]), **forecasts(base))
    new = not LOG.exists()
    with LOG.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns())
        if new:
            w.writeheader()
        w.writerow(row)
    print(f"logged {session}: percentile {row['percentile']*100:.2f}, composite {row['composite']:+.3f}, code {row['code_version']}")


def verify():
    text = LOG.read_bytes()
    lines = text.splitlines(keepends=True)
    header, rows = lines[0], lines[1:]
    reader = csv.DictReader(io.StringIO(text.decode()))
    for i, rec in enumerate(reader):
        before = b"" if i == 0 else b"".join(lines[: i + 1])
        if hashlib.sha256(before).hexdigest() != rec["prev_file_sha256"]:
            sys.exit(f"hash chain broken at row {i + 1} ({rec['session']})")
    print(f"forward log OK: {len(rows)} row(s), chain intact")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["append", "verify"])
    {"append": append, "verify": verify}[ap.parse_args().cmd]()
