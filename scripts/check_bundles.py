"""Compare rebuilt data bundles with the frozen bundle manifest rsi_results/xmarket/freeze/bundles.json.

Each of the 18 cells (CSI300 and CSI800 x Y2016-Y2024; CSI300 Y2022-Y2024 are the pilot bundles T1-T3) is compared
file by file.  Files are grouped by what their bytes depend on:
  content   samplers (*_sampler.pkl), scoring references (*_reference.json), fitted processors (processors.pkl),
            parent_recipe.json, provider_snapshot.json: depend only on the provider data, the code and the recipe
  location  blocks.json, build_manifest.json: also record absolute paths (the dataset module path, the provider path),
            so they match only if the repository and provider sit at the original locations
Equal content files mean the bundle is the one the study trained on.
Usage: python scripts/check_bundles.py --bundles <dir holding xmarket/ and aprime/>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCATION = {"blocks.json", "build_manifest.json"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundles", type=Path, required=True)
    ap.add_argument("--freeze", type=Path, default=ROOT / "rsi_results/xmarket/freeze/bundles.json")
    args = ap.parse_args()
    frozen = json.loads(args.freeze.read_text())
    bad_content = 0
    for cell, rec in frozen.items():
        rel = Path(rec["dir"]).relative_to("/data/rsi_export")  # xmarket/<universe>/<origin> or aprime/<T>
        d = args.bundles / rel
        res = {"content": [0, 0, 0], "location": [0, 0, 0]}  # equal, different, missing
        for name, h in rec["files"].items():
            group = "location" if name in LOCATION else "content"
            p = d / name
            i = 2 if not p.exists() else (0 if sha256(p) == h else 1)
            res[group][i] += 1
            if group == "content" and i:
                bad_content += 1
                print("  %s/%s: %s" % (cell, name, "missing" if i == 2 else "different"))
        print("%-14s content equal/different/missing %s   location-dependent %s" % (cell, res["content"], res["location"]))
    print("content files not equal: %d" % bad_content)


if __name__ == "__main__":
    main()
