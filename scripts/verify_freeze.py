"""Check the frozen files of the preregistration against rsi_results/xmarket/freeze/FREEZE.md.

FREEZE.md lists the sha256 of 12 files at the freeze commit 927c972.  Eleven are code or manifests and must be
byte-identical in this repository.  The twelfth, the preregistration itself, received appended deviation notes after
the freeze (as FREEZE.md states), so its frozen text is checked inside the timestamped archive osf_xmarket_freeze.zip,
whose own sha256 is the one anchored by OpenTimestamps (osf_xmarket_freeze.zip.ots; verify with `ots verify`).
Usage: python scripts/verify_freeze.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "rsi_results/xmarket/freeze"
ZIP_SHA = "e48efccd7237b7068a6a7e4a7bf7a619449171781add4c9dc881f4a14d8babbb"
PREREG = "rsi_docs/xmarket/XMARKET_PREREG_v1_20261207.md"


def h(data):
    return hashlib.sha256(data).hexdigest()


def main():
    text = (FREEZE / "FREEZE.md").read_text(encoding="utf-8")
    listed = re.findall(r"^([0-9a-f]{64})  (\S+)$", text, flags=re.M)
    zbytes = (FREEZE / "osf_xmarket_freeze.zip").read_bytes()
    with zipfile.ZipFile(FREEZE / "osf_xmarket_freeze.zip") as z:
        inside = {Path(n).name: h(z.read(n)) for n in z.namelist() if not n.endswith("/")}
    bad = 0
    print("%-8s %s" % ("ok" if h(zbytes) == ZIP_SHA else "DIFFERS", "osf_xmarket_freeze.zip (timestamped archive)"))
    bad += h(zbytes) != ZIP_SHA
    for sha, rel in listed:
        if rel == PREREG:
            ok = inside.get(Path(rel).name) == sha
            note = "frozen text, checked inside osf_xmarket_freeze.zip (repository copy has the appended deviations)"
        else:
            ok = h((ROOT / rel).read_bytes()) == sha
            note = ""
            if Path(rel).name in inside and inside[Path(rel).name] != sha:
                ok, note = False, "archive copy differs"
        bad += not ok
        print("%-8s %s %s" % ("ok" if ok else "DIFFERS", rel, note))
    print("%d of %d checks passed" % (len(listed) + 1 - bad, len(listed) + 1))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
