"""Derive every bundle's parent_recipe.json from the frozen v3 parent recipe and check it against the freeze.

build_origin.py (rsi_engine/xmarket for the new cells, rsi_engine/aprime for the CSI300 pilot cells Y2022-Y2024)
reads the frozen CMR-Net v3 parent recipe from a hard-coded path and rewrites its split, blocks and CMR-Net structure
for each origin.  This script applies the same rewrite to a given copy of the v3 recipe (configs/
e3_struct_v3_parent_recipe.json in this repository) and a provider calendar, and compares the sha256 of the result with
rsi_results/xmarket/freeze/bundles.json.  It reads only the calendar; it builds no data and trains nothing.
Usage: python scripts/check_parent_recipes.py --recipe configs/e3_struct_v3_parent_recipe.json --provider <provider>
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rsi_engine.aprime import origins as A  # noqa: E402
from rsi_engine.specpilot.data_contract import read_calendar  # noqa: E402
from rsi_engine.xmarket import origins as O  # noqa: E402


def dump(obj):
    """The bytes write_new_json (rsi_engine/specpilot/data_contract.py) writes."""
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def xmarket_recipe(v3, universe, origin, calendar):  # rsi_engine/xmarket/build_origin.py, main()
    b = O.blocks(origin, calendar)
    names = [n for n in O.ORDER if n in b]
    r = copy.deepcopy(v3)
    r["split"] = {n: [b[n]["first"], b[n]["last"]] for n in names}
    r["split"].update(universe=universe, origin=origin, decided="XMARKET_PREREG_v1 (freeze commit)")
    r["promotion_blocks"] = [n for n in names if n in ("TEST", "EXT")]
    r["probe_blocks"] = []
    r["fit_exclude"] = []
    r["parent"]["fit_block"], r["parent"]["selection_block"] = "P_fit", "P_stop"
    r["parent"].update(copy.deepcopy(O.CMR_STRUCTURE[universe]))
    r["source_contract"] = "rsi_engine/xmarket/origins.py (cross-market confirmatory study)"
    r.pop("contract_sha256", None)
    return r


def pilot_recipe(v3, legacy, calendar):  # rsi_engine/aprime/build_origin.py, main()
    b = A.blocks(legacy, calendar)
    names = [n for n in A.ORDER if n in b]
    r = copy.deepcopy(v3)
    r["split"] = {n: [b[n]["first"], b[n]["last"]] for n in names}
    r["split"].update(origin=legacy, decided="2026-11-13 (A' pilot preregistration v1)")
    r["promotion_blocks"] = [n for n in names if n in ("TEST", "EXT")]
    r["probe_blocks"] = []
    r["fit_exclude"] = []
    r["parent"]["fit_block"], r["parent"]["selection_block"] = "P_fit", "P_stop"
    r["source_contract"] = "rsi_engine/aprime/origins.py (A' pilot)"
    r.pop("contract_sha256", None)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--recipe", type=Path, default=ROOT / "configs/e3_struct_v3_parent_recipe.json")
    ap.add_argument("--provider", type=Path, required=True)
    ap.add_argument("--freeze", type=Path, default=ROOT / "rsi_results/xmarket/freeze/bundles.json")
    args = ap.parse_args()
    v3 = json.loads(args.recipe.read_text())
    calendar = read_calendar(args.provider / "calendars/day.txt")
    frozen = json.loads(args.freeze.read_text())
    bad = 0
    for cell, rec in frozen.items():
        u, o = cell.split("/")
        r = pilot_recipe(v3, O.LEGACY[o], calendar) if (u == "csi300" and o in O.LEGACY) else xmarket_recipe(v3, u, o, calendar)
        got = hashlib.sha256(dump(r)).hexdigest()
        want = rec["files"]["parent_recipe.json"]
        bad += got != want
        print("%-14s %s" % (cell, "ok" if got == want else "MISMATCH %s != %s" % (got[:12], want[:12])))
    print("v3 recipe sha256 %s; %d of %d cells match" % (hashlib.sha256(args.recipe.read_bytes()).hexdigest(),
                                                          len(frozen) - bad, len(frozen)))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
