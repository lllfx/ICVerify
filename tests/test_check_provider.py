"""Offline check of scripts/check_provider.py: the seven sh000903 files may match either the study's Tushare-based
hashes or the public CSIndex rebuild hashes, and the report says which.
Usage: python tests/test_check_provider.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_provider as C  # noqa: E402


def main():
    exp = json.loads((ROOT / "data/provider_checksums/csindex_sh000903_expected.json").read_text())["files"]
    for name, v in exp.items():
        rel = "features/sh000903/" + name
        assert C.classify(rel, v["sha256_study"]) == "equal_study", name
        want = "equal_study" if v["sha256_csindex"] == v["sha256_study"] else "equal_csindex"  # identical bytes
        assert C.classify(rel, v["sha256_csindex"]) == want, name
        assert C.classify(rel, "0" * 64) == "different", name
    some_base = next(iter(C.expected_study()))
    if not some_base.startswith("features/sh000903/"):
        assert C.classify(some_base, C.expected_study()[some_base]) == "equal_study"
    print("all checks passed")


if __name__ == "__main__":
    main()
