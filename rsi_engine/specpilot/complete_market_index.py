#!/usr/bin/env python3
"""Fetch CSI100 (000903.SH) history and add it to a new Qlib provider copy.

Only the Tushare index_daily API receives the configured Tushare token. No SDK
is needed. Defaults cover the historical P-only build; no test sampler is read.
"""
from __future__ import annotations

import argparse
import ctypes
import csv
from datetime import date
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import struct
import sys
import time
from urllib.parse import urlsplit
from urllib.error import HTTPError
from urllib.request import Request, urlopen

if __package__:
    from .data_contract import ContractError, read_calendar, sha256, write_new_json
else:
    from data_contract import ContractError, read_calendar, sha256, write_new_json

TS_CODE = "000903.SH"
QLIB_CODE = "sh000903"
FIELDS = ("ts_code", "trade_date", "open", "high", "low", "close", "vol", "amount")
ENV_NAMES = {"TUSHARE_TOKEN", "TUSHARE_API_URL"}
# Last label endpoint of the 2026-11-10 split (promotion window to 2025-06-23); nothing from the sealed period.
FETCH_LIMIT = "2025-06-30"


def credentials(env_file=None):
    values = {}
    if env_file:
        for line in Path(env_file).read_text().splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[7:].strip()
            if line.startswith("#") or "=" not in line:
                continue
            name, value = line.split("=", 1)
            name = name.strip()
            if name in ENV_NAMES:
                parts = shlex.split(value, comments=True)
                values[name] = parts[0] if parts else ""
    for name in ENV_NAMES:
        if os.environ.get(name):
            values[name] = os.environ[name]
    token = values.get("TUSHARE_TOKEN", "").strip()
    if not token:
        raise ContractError("TUSHARE_TOKEN is not configured; credentials must stay outside chat and source files")
    endpoint = values.get("TUSHARE_API_URL", "https://api.tushare.pro").strip()
    url = urlsplit(endpoint)
    if url.scheme not in ("https", "http") or not url.netloc or url.username or url.password:
        raise ContractError("Invalid configured Tushare endpoint")
    return token, endpoint


def request_rows(token, endpoint, start, end):
    body = {"api_name": "index_daily", "token": token,
            "params": {"ts_code": TS_CODE, "start_date": start.replace("-", ""),
                       "end_date": end.replace("-", "")}, "fields": ",".join(FIELDS)}
    req = Request(endpoint, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    # Never print the Request, response message, endpoint or token on failures.
    for attempt in range(4):
        try:
            with urlopen(req, timeout=45) as response:
                result = json.loads(response.read())
        except HTTPError as exc:
            if exc.code != 429:
                raise ContractError("Tushare HTTP request failed; check connectivity and configured endpoint") from None
            result = {"code": 429}
        except Exception:
            raise ContractError("Tushare HTTP request failed; check connectivity and configured endpoint") from None
        if result.get("code") != 429:
            break
        if attempt == 3:
            raise ContractError("Tushare rate limit persisted after 4 attempts (code 429)")
        time.sleep(15 * (attempt + 1))
    if result.get("code") != 0:
        raise ContractError("Tushare index_daily rejected the request (code %s); check account permission/quota" % result.get("code"))
    data = result.get("data") or {}
    fields = data.get("fields") or []
    items = data.get("items") or []
    if not set(FIELDS).issubset(fields) or not items:
        raise ContractError("Tushare returned no usable index_daily data")
    if len(items) >= 5000:
        raise ContractError("Possible Tushare row cap reached")
    if any(len(row) != len(fields) for row in items):
        raise ContractError("Tushare fields and row lengths differ")
    return [{key: value for key, value in zip(fields, row) if key in FIELDS} for row in items]


def validate_rows(rows, start, end, calendar):
    date.fromisoformat(start)
    date.fromisoformat(end)
    cleaned = {}
    for row in rows:
        if row.get("ts_code") != TS_CODE:
            raise ContractError("Index identity mismatch")
        raw_date = str(row["trade_date"])
        if len(raw_date) != 8 or not raw_date.isdigit():
            raise ContractError("Malformed Tushare trade_date")
        day = date(int(raw_date[:4]), int(raw_date[4:6]), int(raw_date[6:])).isoformat()
        if not start <= day <= end or day in cleaned:
            raise ContractError("Out-of-range or duplicate index date")
        record = {"date": day}
        for key in FIELDS[2:]:
            value = float(row[key])
            if not math.isfinite(value) or (key in ("open", "high", "low", "close") and value <= 0) or value < 0:
                raise ContractError("Invalid index numeric field: " + key)
            record[key] = value
        if record["high"] < max(record["open"], record["close"], record["low"]) or record["low"] > min(record["open"], record["close"]):
            raise ContractError("Inconsistent index OHLC values")
        cleaned[day] = record
    expected = [d for d in calendar if start <= d <= end]
    if not expected or set(cleaned) != set(expected):
        missing = len(set(expected) - set(cleaned))
        extra = len(set(cleaned) - set(expected))
        raise ContractError("Index calendar mismatch: missing=%d extra=%d" % (missing, extra))
    return [cleaned[d] for d in expected]


def yearly_windows(start, end):
    first, last = date.fromisoformat(start), date.fromisoformat(end)
    if first > last:
        raise ContractError("start must precede end")
    for year in range(first.year, last.year + 1):
        yield max(first, date(year, 1, 1)).isoformat(), min(last, date(year, 12, 31)).isoformat()


def validated_fetch_rows(fetched, manifest, calendar):
    """Check the archived response chain before trusting the derived CSV."""
    fetched = Path(fetched).resolve()
    if manifest.get("ts_code") != TS_CODE or manifest.get("qlib_code") != QLIB_CODE:
        raise ContractError("Fetch manifest index identity differs")
    windows = list(yearly_windows(manifest["start"], manifest["end"]))
    if manifest["end"] > FETCH_LIMIT:
        raise ContractError("Index repair is limited to P-only endpoints")
    chunks = manifest.get("chunks", [])
    if len(chunks) != len(windows):
        raise ContractError("Response archive does not cover every yearly window")
    rows, names = [], set()
    for chunk, (start, end) in zip(chunks, windows):
        path = (fetched / chunk["path"]).resolve()
        if path in names or not path.is_relative_to(fetched) or not path.is_file():
            raise ContractError("Missing, duplicate or escaped response archive")
        names.add(path)
        if sha256(path) != chunk["sha256"]:
            raise ContractError("Response archive hash differs")
        payload = json.loads(path.read_text())
        if (payload.get("api_name") != "index_daily" or payload.get("ts_code") != TS_CODE
                or payload.get("start") != start or payload.get("end") != end):
            raise ContractError("Response archive identity or yearly window differs")
        raw = payload.get("rows", [])
        if len(raw) != chunk["rows"] or any(set(row) != set(FIELDS) for row in raw):
            raise ContractError("Response archive row count or fields differ")
        rows.extend(validate_rows(raw, start, end, calendar))
    if len(rows) != manifest.get("rows"):
        raise ContractError("Fetch manifest total row count differs")
    csv_path = fetched / "sh000903.csv"
    if sha256(csv_path) != manifest["csv_sha256"]:
        raise ContractError("Fetched CSV hash differs")
    with csv_path.open() as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["date", *FIELDS[2:]]:
            raise ContractError("Fetched CSV fields differ")
        csv_rows = list(reader)
    cleaned = validate_rows(
        [dict(row, ts_code=TS_CODE, trade_date=row["date"].replace("-", "")) for row in csv_rows],
        manifest["start"], manifest["end"], calendar)
    if cleaned != rows:
        raise ContractError("Fetched CSV values differ from response archive")
    return rows


def publish_new_directory(staging, target):
    """Atomically publish on Linux without replacing even an empty target."""
    rename = getattr(ctypes.CDLL(None, use_errno=True), "renameat2", None)
    if rename is None:
        raise ContractError("Atomic no-replace directory publication is unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(staging), -100, os.fsencode(target), 1):
        error = ctypes.get_errno()
        raise OSError(error, "Provider directory could not be published without replacement")


def fetch(args):
    token, endpoint = credentials(args.env_file)
    output = args.out.resolve()
    if output.exists():
        raise FileExistsError("Fetch output must be a new attempt directory")
    calendar = read_calendar(args.base_provider / "calendars/day.txt")
    if args.end > FETCH_LIMIT:
        raise ContractError("Index fetches stop at %s; the sealed period starts 2025-07-01" % FETCH_LIMIT)
    output.mkdir(parents=True)
    rows, chunks = [], []
    try:
        for i, (start, end) in enumerate(yearly_windows(args.start, args.end)):
            chunk = request_rows(token, endpoint, start, end)
            chunk = sorted(chunk, key=lambda r: str(r["trade_date"]))
            path = output / ("response_%04d.json" % i)
            # Persist fields/data only; API metadata may contain credential-bearing messages.
            write_new_json(path, {"api_name": "index_daily", "ts_code": TS_CODE,
                                  "start": start, "end": end, "rows": chunk})
            chunks.append({"path": path.name, "sha256": sha256(path), "rows": len(chunk)})
            rows.extend(chunk)
            if end != args.end:
                time.sleep(10)
        records = validate_rows(rows, args.start, args.end, calendar)
        csv_path = output / "sh000903.csv"
        with csv_path.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["date", *FIELDS[2:]])
            writer.writeheader()
            writer.writerows(records)
        write_new_json(output / "fetch_manifest.json", {
            "source": "Tushare Pro index_daily", "ts_code": TS_CODE, "qlib_code": QLIB_CODE,
            "start": args.start, "end": args.end, "rows": len(records), "chunks": chunks,
            "csv_sha256": sha256(csv_path), "calendar_sha256": sha256(args.base_provider / "calendars/day.txt"),
            "script_sha256": sha256(Path(__file__)), "token_saved": False,
            "units": {"OHLC": "index_points_unadjusted", "vol": "lots", "amount": "thousand_CNY"}})
        print(json.dumps({"status": "fetched_validated", "rows": len(records), "out": str(output)}))
    except Exception:
        write_new_json(output / "FAILED.json", {"status": "fetch_failed", "credentials_saved": False})
        raise


def copy_and_patch(base, fetched, target):
    base, fetched, target = Path(base).resolve(), Path(fetched).resolve(), Path(target).resolve()
    staging = target.with_name(target.name + ".partial")
    if target.exists() or staging.exists() or target == base or target.is_relative_to(base) or base.is_relative_to(target):
        raise ContractError("Target and staging must be fresh and separate from base")
    if (fetched / "FAILED.json").exists():
        raise ContractError("Fetch attempt has a failure marker")
    manifest = json.loads((fetched / "fetch_manifest.json").read_text())
    calendar_path = base / "calendars/day.txt"
    if sha256(calendar_path) != manifest["calendar_sha256"]:
        raise ContractError("Fetched calendar identity differs")
    if (base / "features" / QLIB_CODE).exists():
        raise ContractError("Repair only adds an absent index; it cannot replace existing values")
    calendar = read_calendar(calendar_path)
    rows = validated_fetch_rows(fetched, manifest, calendar)
    files = sorted(p for p in base.rglob("*") if p.is_file())
    size = sum(p.stat().st_size for p in files)
    ancestor = target.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    if shutil.disk_usage(ancestor).free < size + 1024 ** 3:
        raise ContractError("Insufficient free disk for an independent provider copy")
    before = [{"path": str(p.relative_to(base)), "sha256": sha256(p)} for p in files]
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copytree(base, staging, symlinks=False)
        for record in before:
            if sha256(base / record["path"]) != record["sha256"] or sha256(staging / record["path"]) != record["sha256"]:
                raise ContractError("Base changed or independent provider copy differs")
        dest = staging / "features" / QLIB_CODE
        dest.mkdir(parents=True, exist_ok=False)
        first = calendar.index(rows[0]["date"])
        conversions = {"open": ("open", 1), "high": ("high", 1), "low": ("low", 1),
                       "close": ("close", 1), "volume": ("vol", 100), "amount": ("amount", 1000)}
        hashes = {}
        for output, (field, multiplier) in conversions.items():
            values = [float(first)] + [row[field] * multiplier for row in rows]
            path = dest / (output + ".day.bin")
            with path.open("xb") as stream:
                stream.write(struct.pack("<%df" % len(values), *values))
            hashes[path.name] = sha256(path)
        factor = dest / "factor.day.bin"
        with factor.open("xb") as stream:
            stream.write(struct.pack("<%df" % (len(rows) + 1), float(first), *([1.0] * len(rows))))
        hashes[factor.name] = sha256(factor)
        write_new_json(staging / "index_supplement_manifest.json", {
            "source": "Tushare Pro index_daily", "ts_code": TS_CODE, "base_provider": str(base),
            "fetch_manifest_sha256": sha256(fetched / "fetch_manifest.json"),
            "script_sha256": sha256(Path(__file__)), "rows": len(rows), "start": rows[0]["date"],
            "end": rows[-1]["date"], "calendar_offset": first, "index_files": hashes,
            "base_provider_modified": False, "base_files_verified": len(before),
            "base_file_manifest_sha256": hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest(),
            "conversion": {"price": "raw_index_points", "volume": "Tushare_lots_times_100", "amount": "Tushare_thousand_CNY_times_1000", "factor": 1.0}})
        publish_new_directory(staging, target)
    except BaseException:
        if staging.is_dir() and not (staging / "FAILED.json").exists():
            write_new_json(staging / "FAILED.json", {"status": "provider_patch_failed", "target_published": False})
        raise
    print(json.dumps({"status": "independent_provider_created", "provider": str(target), "rows": len(rows), "base_provider_modified": False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("fetch")
    get.add_argument("--base-provider", type=Path, required=True)
    get.add_argument("--start", default="2009-01-01")
    get.add_argument("--end", default="2018-01-31")
    get.add_argument("--env-file", type=Path)
    get.add_argument("--out", type=Path, required=True)
    patch = commands.add_parser("patch")
    patch.add_argument("--base-provider", type=Path, required=True)
    patch.add_argument("--fetched", type=Path, required=True)
    patch.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "fetch":
            fetch(args)
        else:
            copy_and_patch(args.base_provider, args.fetched, args.out)
    except (ContractError, OSError, ValueError, KeyError):
        # Fail without traceback/URL/API messages, which could contain credentials.
        print(json.dumps({"status": "failed", "reason": "configuration_or_data_validation_failed", "credentials_printed": False}))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
