"""Offline checks of scripts/fetch_csi100_csindex.py (no network: the HTTP call is replaced by canned responses).

1. Rows are kept only on calendar trading days (CSIndex also returns some holidays) and converted to Qlib units:
   prices unchanged, volume in shares unchanged, turnover from 100-million CNY to CNY.
2. A calendar trading day missing from the response is an error.
3. The Qlib binary files start with the calendar offset and have one float32 per trading day; factor is 1.
Usage: python tests/test_fetch_csi100_csindex.py
"""
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import fetch_csi100_csindex as F  # noqa: E402

CAL = ["2009-12-30", "2009-12-31", "2010-01-04", "2010-01-05"]


def row(d, close, vol=1e9, value=100.25):
    return {"tradeDate": d.replace("-", ""), "indexCode": "000903", "open": close - 1, "high": close + 1,
            "low": close - 2, "close": close, "tradingVol": vol, "tradingValue": value}


def check_rows():
    raw = [row("2009-12-30", 10.0), row("2009-12-31", 11.0), row("2010-01-01", 11.0),  # 01-01 is a holiday
           row("2010-01-04", 12.5), row("2010-01-05", 13.0)]
    rows = F.to_rows(raw, "2009-12-30", "2010-01-05", CAL)
    assert [r["date"] for r in rows] == ["2009-12-30", "2009-12-31", "2010-01-04", "2010-01-05"], rows
    assert rows[2]["close"] == 12.5 and rows[2]["volume"] == 1e9 and rows[2]["amount"] == 100.25e8, rows[2]
    holiday_null = dict(row("2010-01-01", 0.0), open=None, high=None, low=None, close=None)
    assert len(F.to_rows(raw[:2] + [holiday_null] + raw[3:], "2009-12-30", "2010-01-05", CAL)) == 4
    try:
        F.to_rows(raw[:3] + [dict(raw[3], close=None)] + raw[4:], "2009-12-30", "2010-01-05", CAL)
        raise AssertionError("a null value on a trading day was accepted")
    except F.DataError:
        pass
    try:
        F.to_rows(raw[:3] + raw[4:], "2009-12-30", "2010-01-05", CAL)
        raise AssertionError("a missing trading day was accepted")
    except F.DataError:
        pass


def check_overlap():
    """Yearly windows overlap (CSIndex can drop Dec 31 at a window end): duplicates must agree."""
    raw = [row(d, 10.0 + i) for i, d in enumerate(CAL)]
    assert len(F.to_rows(raw + [row("2009-12-31", 11.0)], CAL[0], CAL[-1], CAL)) == 4
    try:
        F.to_rows(raw + [row("2009-12-31", 99.0)], CAL[0], CAL[-1], CAL)
        raise AssertionError("conflicting duplicate rows were accepted")
    except F.DataError:
        pass
    assert F.windows("2009-01-01", "2010-06-30") == [("2009-01-01", "2010-01-15"), ("2010-01-01", "2010-06-30")]


def check_bins():
    rows = F.to_rows([row(d, 10.0 + i) for i, d in enumerate(CAL)], CAL[1], CAL[-1], CAL)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "sh000903"
        hashes = F.write_bins(rows, CAL, d)
        assert set(hashes) == {"open.day.bin", "high.day.bin", "low.day.bin", "close.day.bin", "volume.day.bin",
                               "amount.day.bin", "factor.day.bin"}, hashes
        data = (d / "close.day.bin").read_bytes()
        vals = struct.unpack("<%df" % (len(data) // 4), data)
        assert vals[0] == 1.0 and vals[1:] == (11.0, 12.0, 13.0), vals  # offset of 2009-12-31 is 1
        f = (d / "factor.day.bin").read_bytes()
        assert struct.unpack("<4f", f) == (1.0, 1.0, 1.0, 1.0)


if __name__ == "__main__":
    check_rows()
    check_overlap()
    check_bins()
    print("all checks passed")
