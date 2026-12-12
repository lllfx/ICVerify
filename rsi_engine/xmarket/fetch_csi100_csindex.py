"""Add the CSI100 index (CSI A100, code 000903; Qlib code sh000903) to a Qlib provider from the public CSIndex data.

The study's provider_v3 took this series from Tushare Pro (rsi_engine/specpilot/complete_market_index.py, kept
unchanged as the record of what was run).  This script uses the index publisher's public endpoint instead, which needs
no account: https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=000903&startDate=YYYYMMDD&endDate=YYYYMMDD
CSIndex reports prices with two decimals and turnover in 100-million CNY with two decimals, so the files written here
agree with the study's files to rounding (docs/DATA.md gives the measured differences) but are not byte-identical;
data/provider_checksums/csindex_sh000903_expected.json holds the sha256 a public-source rebuild should reproduce.

  fetch  --base-provider DIR --out NEW_DIR [--start 2009-01-01 --end 2025-06-30]
         yearly requests; raw responses, sh000903.csv and fetch_manifest.json are written to NEW_DIR
  patch  --base-provider DIR --fetched NEW_DIR --out NEW_PROVIDER
         copies DIR to NEW_PROVIDER and adds features/sh000903/{open,high,low,close,volume,amount,factor}.day.bin
  bins   --base-provider DIR --fetched NEW_DIR --out DIR2
         writes only the seven files into DIR2 (to compare with checksums without copying a provider)
Units written: prices in index points; volume in shares; amount in CNY (tradingValue x 1e8); factor 1.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import struct
import sys
import time
import urllib.request
from pathlib import Path

URL = "https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=000903&startDate=%s&endDate=%s"
QLIB_CODE = "sh000903"
FIELDS = ("open", "high", "low", "close", "volume", "amount")
SEALED_FROM = "2025-07-01"  # the study never reads data from this date on


class DataError(ValueError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_calendar(path):
    return [line.strip() for line in Path(path).read_text().split() if line.strip()]


def request(start, end):
    req = urllib.request.Request(URL % (start.replace("-", ""), end.replace("-", "")),
                                 headers={"User-Agent": "Mozilla/5.0 (ICVerify data rebuild)"})
    payload = json.loads(urllib.request.urlopen(req, timeout=60).read())
    if str(payload.get("code")) != "200":
        raise DataError("CSIndex request failed for %s..%s" % (start, end))
    return payload["data"]


def to_rows(raw, start, end, calendar):
    """Calendar-day rows in Qlib units; non-trading days in the response are dropped, a missing trading day fails.
    CSIndex returns some holidays with null values: those are dropped too; a null value on a trading day fails."""
    trading = set(calendar)
    by_day = {}
    for r in raw:
        d = "%s-%s-%s" % (r["tradeDate"][:4], r["tradeDate"][4:6], r["tradeDate"][6:8])
        if r.get("indexCode") not in (None, "000903"):
            raise DataError("unexpected index code %s" % r.get("indexCode"))
        if d not in trading:
            continue
        if any(r.get(k) is None for k in ("open", "high", "low", "close", "tradingVol", "tradingValue")):
            raise DataError("null value on trading day %s" % d)
        rec = {"date": d, "open": float(r["open"]), "high": float(r["high"]), "low": float(r["low"]),
               "close": float(r["close"]), "volume": float(r["tradingVol"]), "amount": float(r["tradingValue"]) * 1e8}
        if d in by_day and by_day[d] != rec:
            raise DataError("overlapping windows disagree on %s" % d)
        by_day[d] = rec
    days = [d for d in calendar if start <= d <= end]
    missing = [d for d in days if d not in by_day]
    if missing:
        raise DataError("%d trading days missing from CSIndex, first %s" % (len(missing), missing[0]))
    return [by_day[d] for d in days]


def windows(start, end, overlap_to="01-15"):
    """Yearly request windows; each runs into the next year (CSIndex can drop Dec 31 at a window end)."""
    out = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        out.append((max(start, "%d-01-01" % y), min(end, "%d-%s" % (y + 1, overlap_to))))
    return out


def write_bins(rows, calendar, dest):
    """Qlib day binaries: float32 little endian, first value = calendar index of the first row."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    first = calendar.index(rows[0]["date"])
    if calendar[first:first + len(rows)] != [r["date"] for r in rows]:
        raise DataError("rows are not contiguous on the calendar")
    hashes = {}
    for field in FIELDS + ("factor",):
        values = [float(first)] + [1.0 if field == "factor" else r[field] for r in rows]
        path = dest / ("%s.day.bin" % field)
        with path.open("xb") as stream:
            stream.write(struct.pack("<%df" % len(values), *values))
        hashes[path.name] = sha256(path)
    return hashes


def fetch(base, out, start, end):
    if end >= SEALED_FROM:
        raise DataError("fetches stop before %s" % SEALED_FROM)
    calendar = read_calendar(Path(base) / "calendars/day.txt")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    raw, chunks = [], []
    for a, b in windows(start, end):
        data = request(a, b)
        path = out / ("response_%s.json" % a[:4])
        path.write_text(json.dumps({"start": a, "end": b, "rows": data}, ensure_ascii=False, sort_keys=True))
        chunks.append({"path": path.name, "sha256": sha256(path), "rows": len(data)})
        raw.extend(data)
        time.sleep(1)
    rows = to_rows(raw, start, end, calendar)
    with (out / "sh000903.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=("date",) + FIELDS)
        w.writeheader()
        w.writerows(rows)
    (out / "fetch_manifest.json").write_text(json.dumps({
        "source": "CSIndex public index-perf endpoint", "url": URL % ("<start>", "<end>"), "qlib_code": QLIB_CODE,
        "start": start, "end": end, "rows": len(rows), "chunks": chunks, "csv_sha256": sha256(out / "sh000903.csv"),
        "calendar_sha256": sha256(Path(base) / "calendars/day.txt"),
        "units": {"price": "index points", "volume": "shares", "amount": "CNY (tradingValue x 1e8)"}}, indent=1))
    print(json.dumps({"status": "fetched", "rows": len(rows), "out": str(out)}))


def load_rows(base, fetched):
    manifest = json.loads((Path(fetched) / "fetch_manifest.json").read_text())
    if sha256(Path(base) / "calendars/day.txt") != manifest["calendar_sha256"]:
        raise DataError("calendar differs from the one used for the fetch")
    raw = []
    for c in manifest["chunks"]:
        p = Path(fetched) / c["path"]
        if sha256(p) != c["sha256"]:
            raise DataError("response archive %s changed" % c["path"])
        raw.extend(json.loads(p.read_text())["rows"])
    calendar = read_calendar(Path(base) / "calendars/day.txt")
    return to_rows(raw, manifest["start"], manifest["end"], calendar), calendar


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--base-provider", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    f.add_argument("--start", default="2009-01-01")
    f.add_argument("--end", default="2025-06-30")
    for name in ("patch", "bins"):
        p = sub.add_parser(name)
        p.add_argument("--base-provider", type=Path, required=True)
        p.add_argument("--fetched", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(a.base_provider, a.out, a.start, a.end)
        return
    rows, calendar = load_rows(a.base_provider, a.fetched)
    if a.cmd == "bins":
        print(json.dumps(write_bins(rows, calendar, a.out), indent=1))
        return
    if (a.base_provider / "features" / QLIB_CODE).exists():
        raise DataError("base provider already has %s" % QLIB_CODE)
    if a.out.exists():
        raise DataError("output provider must be new")
    shutil.copytree(a.base_provider, a.out, symlinks=False)
    hashes = write_bins(rows, calendar, a.out / "features" / QLIB_CODE)
    (a.out / "index_supplement_manifest.json").write_text(json.dumps({
        "source": "CSIndex public index-perf endpoint", "qlib_code": QLIB_CODE, "rows": len(rows),
        "start": rows[0]["date"], "end": rows[-1]["date"], "index_files": hashes,
        "fetch_manifest_sha256": sha256(Path(a.fetched) / "fetch_manifest.json")}, indent=1))
    print(json.dumps({"status": "provider_created", "provider": str(a.out), "rows": len(rows)}))


if __name__ == "__main__":
    try:
        main()
    except DataError as e:
        sys.exit("error: %s" % e)
