#!/usr/bin/env bash
# Rebuild the study's Qlib provider (provider_v3) and its 18 data bundles from public sources, then check them.
# Read docs/DATA.md first: the public Qlib CN bundle is a moving snapshot, so a byte-identical provider is not
# guaranteed.  The CSI100 index series comes from the public CSIndex endpoint (no account); the study itself used a
# Tushare Pro copy that agrees with it to rounding (docs/DATA.md), available as the optional step index_tushare.
#
# Steps (each can be run alone: bash scripts/rebuild_data.sh <step>):
#   download  Qlib public CN daily bundle into $QLIB_CN (python -m qlib.run.get_data), then optionally update it with
#             Qlib's Yahoo collector (upstream qlib/scripts/data_collector/yahoo) until it covers 2025-06-30
#   dev       cut it at 2025-06-30            -> $WORK/cn_data_dev_20250630   (rsi_engine/seal/build_dev_provider.py)
#   index     add the CSI100 index sh000903 from CSIndex -> $PROVIDER         (scripts/fetch_csi100_csindex.py)
#   index_tushare  the study's original route via Tushare Pro (needs TUSHARE_TOKEN; rsi_engine/specpilot/complete_market_index.py)
#   check     compare $PROVIDER with data/provider_checksums                  (scripts/check_provider.py)
#   recipes   derive each bundle's parent_recipe.json and compare with the freeze (scripts/check_parent_recipes.py)
#   bundles   build the 3 pilot bundles (CSI300 T1-T3 = Y2022-Y2024) and the 15 new bundles, then compare with
#             rsi_results/xmarket/freeze/bundles.json (scripts/check_bundles.py).  Needs scripts/setup_paths.sh first:
#             build_origin writes to the hard-coded /data/rsi_export/{aprime,xmarket}.
#
# Environment: QLIB_CN (default ~/.qlib/qlib_data/cn_data), WORK (default ./work), PROVIDER (default
# $WORK/provider_v3), BUNDLES (directory that /data/rsi_export/{xmarket,aprime} link to), PYTHON (default python),
# TUSHARE_TOKEN (index_tushare only; never put it on the command line or in a file under version control).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
QLIB_CN="${QLIB_CN:-$HOME/.qlib/qlib_data/cn_data}"
WORK="${WORK:-$ROOT/work}"
PROVIDER="${PROVIDER:-$WORK/provider_v3}"
DEV="$WORK/cn_data_dev_20250630"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
step="${1:-all}"
mkdir -p "$WORK"

do_download() {
  "$PY" -m qlib.run.get_data qlib_data --target_dir "$QLIB_CN" --region cn --interval 1d
  last=$(tail -1 "$QLIB_CN/calendars/day.txt")
  echo "downloaded bundle ends on $last; sha256 of its calendar: $(sha256sum "$QLIB_CN/calendars/day.txt" | cut -c1-64)"
  echo "the study's source bundle ended on 2026-01-06 with calendar sha256 43741d7d10540daa... (docs/DATA.md)"
  if [[ "$last" < "2025-06-30" ]]; then
    echo "the bundle ends before 2025-06-30: update it with Qlib's Yahoo collector (docs/DATA.md, step 1b) and rerun 'dev'"
  fi
}
do_dev() {
  "$PY" rsi_engine/seal/build_dev_provider.py --source "$QLIB_CN" --out "$DEV" --cutoff 2025-06-30
}
do_index() {
  "$PY" scripts/fetch_csi100_csindex.py fetch --base-provider "$DEV" --start 2009-01-01 --end 2025-06-30 \
    --out "$WORK/index_fetch_csindex"
  "$PY" scripts/fetch_csi100_csindex.py patch --base-provider "$DEV" --fetched "$WORK/index_fetch_csindex" \
    --out "$PROVIDER"
}
do_index_tushare() {
  : "${TUSHARE_TOKEN:?export TUSHARE_TOKEN in this shell (Tushare Pro index_daily); it is read from the environment only}"
  "$PY" rsi_engine/specpilot/complete_market_index.py fetch --base-provider "$DEV" --start 2009-01-01 --end 2025-06-30 \
    --out "$WORK/index_fetch"
  "$PY" rsi_engine/specpilot/complete_market_index.py patch --base-provider "$DEV" --fetched "$WORK/index_fetch" \
    --out "$PROVIDER"
}
do_check() {
  "$PY" scripts/check_provider.py --provider "$PROVIDER" --report "$WORK/provider_diff.json"
}
do_recipes() {
  "$PY" scripts/check_parent_recipes.py --provider "$PROVIDER"
}
do_bundles() {
  : "${BUNDLES:?set BUNDLES and run scripts/setup_paths.sh --apply first}"
  for t in T1 T2 T3; do
    "$PY" -m rsi_engine.aprime.build_origin --origin "$t" --out /data/rsi_export/aprime/"$t" --provider "$PROVIDER"
  done
  for u in csi300 csi800; do
    for y in 2016 2017 2018 2019 2020 2021 2022 2023 2024; do
      if [ "$u" = csi300 ] && [ "$y" -ge 2022 ]; then continue; fi  # the pilot bundles above
      "$PY" -m rsi_engine.xmarket.build_origin --universe "$u" --origin "Y$y" --provider "$PROVIDER"
    done
  done
  "$PY" scripts/check_bundles.py --bundles "$BUNDLES"
}

case "$step" in
  download) do_download ;; dev) do_dev ;; index) do_index ;; index_tushare) do_index_tushare ;; check) do_check ;;
  recipes) do_recipes ;;
  bundles) do_bundles ;;
  all) do_download; do_dev; do_index; do_check; do_recipes; do_bundles ;;
  *) echo "unknown step: $step"; exit 2 ;;
esac
