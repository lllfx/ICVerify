"""Checks of rsi_engine/xmarket/bundle_manifest.py on fake bundles (no data needed).

1. Every file of a bundle is listed under its path relative to the bundle, with its sha256; the listing is sorted.
2. The CMR-Net structure in parent_recipe.json must equal origins.CMR_STRUCTURE of the bundle's universe; a CSI800
   bundle built with CSI300's structure (the batch-2 mistake) raises ValueError.
Usage: python -m rsi_engine.xmarket.test_bundle_manifest
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

from rsi_engine.xmarket import bundle_manifest as M, origins as O


def fake_bundle(root, universe, origin, structure):
    d = Path(root) / universe / origin
    (d / "sub").mkdir(parents=True)
    (d / "b.bin").write_bytes(b"\x00\x01" * 1000)
    (d / "sub" / "a.txt").write_text("alpha")
    (d / "parent_recipe.json").write_text(json.dumps({"parent": dict(structure, d_model=256)}))
    return d


def with_dirs(root, fn):
    saved = O.bundle_dir
    O.bundle_dir = lambda u, o: Path(root) / u / o
    try:
        return fn()
    finally:
        O.bundle_dir = saved


def check_hashes_and_order():
    with tempfile.TemporaryDirectory() as root:
        d = fake_bundle(root, "csi300", "Y2016", O.CMR_STRUCTURE["csi300"])
        res = with_dirs(root, lambda: M.manifest([("csi300", "Y2016")]))
        cell = res["csi300/Y2016"]
        assert list(cell["files"]) == sorted(cell["files"]) == ["b.bin", "parent_recipe.json", "sub/a.txt"], cell
        assert cell["files"]["b.bin"] == hashlib.sha256(b"\x00\x01" * 1000).hexdigest()
        assert cell["files"]["sub/a.txt"] == hashlib.sha256(b"alpha").hexdigest()
        assert cell["dir"] == str(d) and cell["parent"]["down_count"] == 1


def check_structure_mismatch():
    with tempfile.TemporaryDirectory() as root:
        fake_bundle(root, "csi800", "Y2016", O.CMR_STRUCTURE["csi300"])  # CSI300's structure in a CSI800 bundle
        try:
            with_dirs(root, lambda: M.manifest([("csi800", "Y2016")]))
            raise AssertionError("a wrong CMR-Net structure was accepted")
        except ValueError:
            pass


def main():
    check_hashes_and_order()
    check_structure_mismatch()
    print("all checks passed")


if __name__ == "__main__":
    main()
