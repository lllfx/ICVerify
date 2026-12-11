#!/usr/bin/env bash
# Create the absolute paths that the frozen code expects, as symlinks into your own locations.
#
# The study code was frozen (rsi_results/xmarket/freeze/FREEZE.md) with a few absolute paths written into it.  They
# are kept unchanged so that the frozen files stay byte-identical; instead, this script links each path to a location
# you choose.  It prints the commands by default and runs them only with --apply (most need root, or run the study in
# a container where these paths can be bind-mounted).
#
#   hard-coded path (file that holds it)                                  -> what it must point to
#   /data/rsi_export/xmarket          (rsi_engine/xmarket/origins.py BUNDLES)       -> $BUNDLES/xmarket   (written by build_origin)
#   /data/rsi_export/aprime           (xmarket/origins.py PILOT_BUNDLES, aprime/model_job.py BUNDLES) -> $BUNDLES/aprime
#   /data/rsi_export/e3_struct_v3/evaluator/parent_recipe.json (xmarket+aprime build_origin.py V3_RECIPE)
#                                                                          -> configs/e3_struct_v3_parent_recipe.json
#   /data/rsi_export/e3_struct/paper  (default of env E3S_PAPER; set E3S_PAPER instead, see make_e3s_paper.sh)
#   /hyz/hyz/StockResearch/qlib/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml
#                                     (rsi_engine/aprime/model_job.py LGB_CONFIG) -> third_party/qlib_examples/...
#   /data/MASTER_copy/rsi_runs/specpilot_v2_data/provider_v3 (aprime/origins.py PROVIDER; default of --provider)
#                                                                          -> $PROVIDER
#   /root/mambaforge/envs/mamba_qlib_26/bin/python (xmarket/run_formal.sh PY, aprime/run_queue.py PY)
#                                                                          -> $PYTHON
#   /dev/shm/xmarket_<universe>_<origin> (run_queue.py / run_formal.sh P_fit cache; needs tens of GB of /dev/shm for CSI800)
#
# Usage: BUNDLES=/big/disk/bundles PROVIDER=/big/disk/provider_v3 PYTHON=$(which python) bash scripts/setup_paths.sh [--apply]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${BUNDLES:?set BUNDLES to the directory that will hold xmarket/ and aprime/ bundles}"
: "${PROVIDER:?set PROVIDER to the rebuilt provider_v3 directory}"
: "${PYTHON:?set PYTHON to the python of the study environment}"
APPLY=0; [ "${1:-}" = "--apply" ] && APPLY=1
run() { if [ $APPLY = 1 ]; then echo "+ $*"; "$@"; else echo "$*"; fi; }
link() {  # link <target> <path>
  run mkdir -p "$(dirname "$2")"
  run ln -sfn "$1" "$2"
}
run mkdir -p "$BUNDLES/xmarket" "$BUNDLES/aprime"
link "$BUNDLES/xmarket" /data/rsi_export/xmarket
link "$BUNDLES/aprime" /data/rsi_export/aprime
link "$ROOT/configs/e3_struct_v3_parent_recipe.json" /data/rsi_export/e3_struct_v3/evaluator/parent_recipe.json
link "$ROOT/third_party/qlib_examples/workflow_config_lightgbm_Alpha158.yaml" \
     /hyz/hyz/StockResearch/qlib/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml
link "$PROVIDER" /data/MASTER_copy/rsi_runs/specpilot_v2_data/provider_v3
link "$PYTHON" /root/mambaforge/envs/mamba_qlib_26/bin/python
[ $APPLY = 1 ] || echo "(dry run: re-run with --apply to create the links)"
