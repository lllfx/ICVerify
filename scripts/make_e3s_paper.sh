#!/usr/bin/env bash
# Build the "paper tree" that struct_lib.paper_imports() puts first on sys.path (env E3S_PAPER).
#
# During the study E3S_PAPER pointed at a private copy of the CMR-Net paper code outside the repository.  The run
# records show what that copy provided and what it did not:
#   * base_model.py came from it (sha256 e05f08db..., identical to both copies in this repository);
#   * the layers/ package did NOT come from it: the TimeMixer/iTransformer/DUET/LIFT runs record that every
#     layers/*.py they imported was the repository-root layers/ (result.json, selection.imported_sha256);
#   * src.DownGate_static (CMR-Net), base_model_qlib and the vendored Qlib come from it.
# This script therefore links exactly those pieces from AAAI27_Code_and_Data_Supplement_20260729/ into
# .e3s_paper/ and deliberately leaves out layers/, so that the root layers/ is used, as in the runs.  Pointing
# E3S_PAPER at AAAI27_Code_and_Data_Supplement_20260729 directly would pick up its layers/, two files of which
# (linear_extractor_cluster.py, linear_pattern_extractor.py, used by DUET) differ from the root copies.
# Open point (see README, "Known gaps"): the authors still have to confirm by checksum that the private copy's
# src/DownGate_static.py, src/DownGate.py and base_model_qlib.py equal the supplement versions linked here.
#
# Usage: bash scripts/make_e3s_paper.sh            then  export E3S_PAPER="$PWD/.e3s_paper"
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SUP="$ROOT/AAAI27_Code_and_Data_Supplement_20260729"
OUT="$ROOT/.e3s_paper"
rm -rf "$OUT"
mkdir -p "$OUT/src"
ln -s "$SUP/base_model.py" "$OUT/base_model.py"
ln -s "$SUP/base_model_qlib.py" "$OUT/base_model_qlib.py"
ln -s "$SUP/src/DownGate.py" "$OUT/src/DownGate.py"
ln -s "$SUP/src/DownGate_static.py" "$OUT/src/DownGate_static.py"
ln -s "$SUP/third_party" "$OUT/third_party"
echo "E3S_PAPER tree ready: $OUT"
echo "export E3S_PAPER=$OUT"
