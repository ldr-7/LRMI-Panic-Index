import csv
import hashlib

import pytest

import research.forward_log as fl


def _write_chain(path, sessions):
    for s in sessions:
        prev = hashlib.sha256(path.read_bytes() if path.exists() else b"").hexdigest()
        new = not path.exists()
        with path.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["session", "percentile", "prev_file_sha256"])
            if new:
                w.writeheader()
            w.writerow(dict(session=s, percentile=0.5, prev_file_sha256=prev))


def test_verify_detects_revised_row(tmp_path, monkeypatch):
    log = tmp_path / "forward_log.csv"
    _write_chain(log, ["2026-12-08", "2026-12-09", "2026-12-10"])
    monkeypatch.setattr(fl, "LOG", log)
    fl.verify()
    log.write_text(log.read_text().replace("2026-12-08,0.5", "2026-12-08,0.9", 1))
    with pytest.raises(SystemExit, match="hash chain broken"):
        fl.verify()
