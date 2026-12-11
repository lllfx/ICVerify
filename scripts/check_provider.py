"""Compare a rebuilt Qlib provider with the checksums of the provider used in the study (provider_v3).

data/provider_checksums/provider_v3_MANIFEST.json.gz is the MANIFEST.json that rsi_engine/seal/build_dev_provider.py
wrote for the 2025-06-30 development provider (one sha256 per calendar, instrument and feature file);
provider_v3_index_supplement_manifest.json lists the seven sh000903 (CSI100 index) files that
rsi_engine/specpilot/complete_market_index.py added on top of it.  Reads only file bytes; prints a summary per top-level
directory and per field, and writes the full list of differing files with --report.
Usage: python scripts/check_provider.py --provider <dir> [--report diff.json]
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMS = ROOT / "data/provider_checksums"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def expected():
    base = json.loads(gzip.open(SUMS / "provider_v3_MANIFEST.json.gz", "rt").read())["files"]
    idx = json.loads((SUMS / "provider_v3_index_supplement_manifest.json").read_text())["index_files"]
    out = dict(base)
    out.update({"features/sh000903/" + name: h for name, h in idx.items()})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", type=Path, required=True)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    want = expected()
    have = {p.relative_to(args.provider).as_posix() for p in args.provider.rglob("*")
            if p.is_file() and p.relative_to(args.provider).parts[0] in ("calendars", "instruments", "features")}
    status, diff = Counter(), {"mismatch": [], "missing": [], "extra": sorted(have - set(want))}
    for rel, h in sorted(want.items()):
        kind = rel.split("/")[0] if not rel.startswith("features/") else "features/*/" + rel.rsplit("/", 1)[1]
        if rel not in have:
            status[(kind, "missing")] += 1
            diff["missing"].append(rel)
        elif sha256(args.provider / rel) == h:
            status[(kind, "equal")] += 1
        else:
            status[(kind, "different")] += 1
            diff["mismatch"].append(rel)
    for kind in sorted({k for k, _ in status}):
        print("%-28s equal %6d  different %6d  missing %6d" % (kind, status[(kind, "equal")],
                                                              status[(kind, "different")], status[(kind, "missing")]))
    print("files expected %d, equal %d, different %d, missing %d, extra %d" % (
        len(want), sum(v for (k, s), v in status.items() if s == "equal"), len(diff["mismatch"]), len(diff["missing"]),
        len(diff["extra"])))
    if args.report:
        args.report.write_text(json.dumps(diff, indent=1))


if __name__ == "__main__":
    main()
