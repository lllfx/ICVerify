"""Manifest of the data bundles of the cross-market study (XMARKET_PREREG_v1, section 10, freeze list).

For each cell (universe, origin): every file of origins.bundle_dir() with its sha256, keyed by the path relative to
the bundle and sorted, and the parent recipe of parent_recipe.json.  The CMR-Net structure in that recipe must equal
origins.CMR_STRUCTURE of the universe (batch 2 once wrote CSI300's structure into a CSI800 bundle); otherwise
ValueError.  Reads bytes only; no score is computed or opened.
Usage: python -m rsi_engine.xmarket.bundle_manifest --out rsi_results/xmarket/freeze/bundles.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from rsi_engine.xmarket import origins as O

CHUNK = 1 << 20


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def manifest(cells):
    """{"<universe>/<origin>": {"dir", "files": {relative path: sha256}, "parent"}} for [(universe, origin)]."""
    out = {}
    for u, o in cells:
        d = Path(O.bundle_dir(u, o))
        parent = json.loads((d / "parent_recipe.json").read_text())["parent"]
        want = O.CMR_STRUCTURE[u]
        got = {k: parent.get(k) for k in want}
        if got != want:
            raise ValueError("CMR-Net structure of %s/%s is %s, expected %s" % (u, o, got, want))
        files = sorted(p for p in d.rglob("*") if p.is_file())
        out["%s/%s" % (u, o)] = {"dir": str(d), "files": {p.relative_to(d).as_posix(): sha256(p) for p in files},
                                 "parent": parent}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = manifest([(u, o) for u in O.UNIVERSES for o in O.ORIGINS])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, sort_keys=False))
    print("%d cells, %d files" % (len(res), sum(len(c["files"]) for c in res.values())))


if __name__ == "__main__":
    main()
