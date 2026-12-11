#!/usr/bin/env bash
# Rebuild the study's Qlib provider (provider_v3) and its 18 data bundles from public sources, then check them.
# Read docs/DATA.md first.  The CSI100 index series comes from the public CSIndex endpoint (no account); the study itself used a
# Tushare Pro copy that agrees with it to rounding (docs/DATA.md), available as the optional step index_tushare.
#
# Steps (each can be run alone: bash scripts/rebuild_data.sh <step>):
#   download  release 2026-01-06 of github.com/chenditc/investment_data (sha256-checked) into $QLIB_CN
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
  # The study's source data is release 2026-01-06 of the community dataset that Qlib's documentation points to
  # (github.com/chenditc/investment_data, Apache-2.0); all 60,168 files were checked identical on 2026-12-11.
  local url=https://github.com/chenditc/investment_data/releases/download/2026-01-06/qlib_bin.tar.gz
  local tgz="$WORK/qlib_bin_2026-01-06.tar.gz"
  [ -f "$tgz" ] || curl -L --retry 10 -C - -o "$tgz" "$url"
  echo "556f9da869f01184bd44a1d3f8f9ff8bbdb3b031f8b8fccaaa6b120803ac50e4  $tgz" | sha256sum -c -
  mkdir -p "$QLIB_CN"
  tar -xzf "$tgz" -C "$QLIB_CN" --strip-components=1
  echo "calendar sha256 $(sha256sum "$QLIB_CN/calendars/day.txt" | cut -c1-64) (study: 43741d7d10540daa...)"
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
