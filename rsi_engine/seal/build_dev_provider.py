"""Build a development Qlib provider truncated at a cutoff date.

The output contains no calendar day, instrument interval or feature value
after the cutoff.  It is the only market data allowed on the agent machine.
Verification is a separate program (verify_dev_provider.py) that does not
import this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

CUTOFF = "2025-06-30"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_calendar(path):
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def truncate_bin(src, dst, last_index):
    data = np.fromfile(src, dtype="<f4")
    if len(data) == 0 or not float(data[0]).is_integer():
        raise ValueError("Malformed Qlib bin: " + str(src))
    keep = last_index - int(data[0]) + 1
    if keep <= 0:
        return False
    data[: 1 + keep].tofile(dst)
    return True


def build(source, out, cutoff=CUTOFF):
    source, out = Path(source).resolve(), Path(out).resolve()
    if out.exists():
        raise FileExistsError("Refusing to overwrite " + str(out))
    calendar = read_calendar(source / "calendars/day.txt")
    if calendar != sorted(calendar) or calendar[0] > cutoff:
        raise ValueError("Unsorted calendar or cutoff before first day")
    kept_days = [d for d in calendar if d <= cutoff]
    last_index = len(kept_days) - 1
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    (partial / "calendars").mkdir(parents=True)
    (partial / "instruments").mkdir()
    text = "\n".join(kept_days) + "\n"
    (partial / "calendars/day.txt").write_text(text)
    (partial / "calendars/day_future.txt").write_text(text)

    for inst in sorted((source / "instruments").glob("*.txt")):
        rows = []
        for line in inst.read_text().splitlines():
            if not line.strip():
                continue
            code, start, end = line.split("\t")
            if start <= cutoff:
                rows.append("\t".join([code, start, min(end, cutoff)]))
        (partial / "instruments" / inst.name).write_text("\n".join(rows) + ("\n" if rows else ""))

    written = dropped = 0
    for stock in sorted((source / "features").iterdir()):
        for src in sorted(stock.glob("*.bin")):
            dst = partial / "features" / stock.name / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if truncate_bin(src, dst, last_index):
                written += 1
            else:
                dropped += 1
        target = partial / "features" / stock.name
        if target.exists() and not any(target.iterdir()):
            target.rmdir()

    files = sorted(p for p in partial.rglob("*") if p.is_file())
    manifest = {
        "schema_version": 1, "cutoff": cutoff, "source": str(source),
        "source_calendar_sha256": sha256(source / "calendars/day.txt"),
        "source_last_day": calendar[-1], "last_day": kept_days[-1], "days": len(kept_days),
        "bin_files_written": written, "bin_files_dropped_no_data_before_cutoff": dropped,
        "builder_sha256": sha256(Path(__file__)),
        "files": {str(p.relative_to(partial)): sha256(p) for p in files},
    }
    (partial / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
    os.rename(partial, out)
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("/root/.qlib/qlib_data/cn_data"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cutoff", default=CUTOFF)
    args = ap.parse_args()
    m = build(args.source, args.out, args.cutoff)
    print(json.dumps({k: v for k, v in m.items() if k != "files"}, indent=1))


if __name__ == "__main__":
    main()
