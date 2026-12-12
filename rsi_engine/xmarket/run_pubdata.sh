#!/usr/bin/env bash
# Public-data replication (XMARKET_PREREG_v1, addendum P).  Steps, in order; each runs alone:
#   data        investment_data 2026-01-06 (sha256-checked) -> cut at 2025-06-30 -> add CSI100 from the 2026-12-11
#               CSIndex archive -> provider_pub; then compare with provider_v3 (expected: only sh000903 files differ)
#   bundles     build the 18 bundles from provider_pub into the pubdata locations (origins.BUNDLES / PILOT_BUNDLES on
#               this branch), write bundles_pub.json and the list of files that differ from the frozen bundles.json
#   probe       20 probe runs (10 model arms x CSI800 Y2016, CSI300 Y2022; seed 0), then probe_compare -> affected arms
#   rerun       retrain the affected arms on all cells: run_formal.sh for the cells the main study trained, model_job
#               directly for the reused pilot cells (CSI300 Y2022-Y2024 of GRU, MASTER, CMR-Net)
#   assemble    symbolic-link trees in the main study's layout (assemble_runs.py)
#   analyze     check_runs, analyze --check-only, then the single run of the frozen analyze.py
#   compare     replication criteria P1-P4 (compare_pubdata.py)
# Training jobs get exactly the environment run_queue.py gives them.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY=/root/mambaforge/envs/mamba_qlib_26/bin/python
D=/data/rsi_export/pubdata
TGZ_SHA=556f9da869f01184bd44a1d3f8f9ff8bbdb3b031f8b8fccaaa6b120803ac50e4
CSINDEX_FETCH=/data/rsi_export/csindex_fetch_20261211
CSINDEX_MANIFEST_SHA=75c1ca01992d3b0305795a1a9f88e3eb64cd700d7b910700ce748831599417dd
PROVIDER_V3=rsi_runs/specpilot_v2_data/provider_v3
PUB="$D/provider_pub"
RES=rsi_results/xmarket/pubdata_001
PROBE=rsi_runs/xmarket/pubdata_probe
RUNS=rsi_runs/xmarket/pubdata_001
ASM=rsi_runs/xmarket/pubdata_assembled
MAIN=rsi_runs/xmarket/formal_001
PILOT=rsi_runs/aprime/pilot_001
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
mkdir -p "$D" "$RES"

job() {  # job <gpu|cpu> <model> <universe> <origin> <seed> <out>   (environment as in run_queue.py)
  local slot=$1 m=$2 u=$3 o=$4 s=$5 out=$6
  mkdir -p "$(dirname "$out")"
  env -u XARCH_FIT_CACHE CUBLAS_WORKSPACE_CONFIG=":4096:8" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    CUDA_VISIBLE_DEVICES="$([ "$slot" = cpu ] && echo "" || echo "$slot")" \
    "$PY" -m rsi_engine.xmarket.model_job --model "$m" --universe "$u" --origin "$o" --seed "$s" --out "$out" \
    > "$out.log" 2>&1
}

do_data() {
  local tgz="$D/qlib_bin_2026-01-06.tar.gz"
  [ -f "$tgz" ] || curl -L --retry 10 -C - -o "$tgz" https://github.com/chenditc/investment_data/releases/download/2026-01-06/qlib_bin.tar.gz
  echo "$TGZ_SHA  $tgz" | sha256sum -c -
  echo "$CSINDEX_MANIFEST_SHA  $CSINDEX_FETCH/fetch_manifest.json" | sha256sum -c -
  rm -rf "$D/cn_data" && mkdir -p "$D/cn_data" && tar -xzf "$tgz" -C "$D/cn_data" --strip-components=1
  "$PY" rsi_engine/seal/build_dev_provider.py --source "$D/cn_data" --out "$D/cn_data_dev" --cutoff 2025-06-30
  "$PY" rsi_engine/xmarket/fetch_csi100_csindex.py patch --base-provider "$D/cn_data_dev" --fetched "$CSINDEX_FETCH" --out "$PUB"
  (diff -rq "$PUB" "$PROVIDER_V3" || true) > "$RES/provider_diff.txt"
  echo "provider differences: $(wc -l < "$RES/provider_diff.txt") (expected: the five sh000903 value files and the two manifests)"
  cat "$RES/provider_diff.txt"
}

do_bundles() {
  for t in T1 T2 T3; do
    "$PY" -m rsi_engine.aprime.build_origin --origin "$t" --out "/data/rsi_export/aprime_pub/$t" --provider "$PUB"
  done
  for u in csi300 csi800; do
    for y in 2016 2017 2018 2019 2020 2021 2022 2023 2024; do
      if [ "$u" = csi300 ] && [ "$y" -ge 2022 ]; then continue; fi
      "$PY" -m rsi_engine.xmarket.build_origin --universe "$u" --origin "Y$y" --provider "$PUB"
    done
  done
  "$PY" -m rsi_engine.xmarket.bundle_manifest --out "$RES/bundles_pub.json"
  "$PY" - "$RES/bundles_pub.json" rsi_results/xmarket/freeze/bundles.json "$RES/bundles_diff.json" <<'PYEOF'
import json, sys
pub, main = (json.load(open(p)) for p in sys.argv[1:3])
diff = {c: sorted(f for f in pub[c]["files"] if pub[c]["files"][f] != main[c]["files"].get(f)) for c in pub}
json.dump(diff, open(sys.argv[3], "w"), indent=1)
print({c: len(v) for c, v in diff.items()})
PYEOF
}

do_probe() {
  local i=0 gpus=(${GPUS//,/ })
  for cell in csi800:Y2016 csi300:Y2022; do
    local u=${cell%%:*} o=${cell##*:}
    for m in lgbm lgbm_lr005 lgbm_pilot gru master cmrnet timemixer itransformer duet lift; do
      local out="$PROBE/$u/$m/$o/seed_0"
      [ -f "$out/result.json" ] && continue
      if [[ $m == lgbm* ]]; then job cpu "$m" "$u" "$o" 0 "$out" &
      else job "${gpus[$((i % ${#gpus[@]}))]}" "$m" "$u" "$o" 0 "$out" & i=$((i + 1)); fi
      if (( i % ${#gpus[@]} == 0 )); then wait; fi
    done
  done
  wait
  "$PY" -m rsi_engine.xmarket.probe_compare --probe "$PROBE" --main-runs "$MAIN" --pilot-runs "$PILOT" --out "$RES/probe_result.json"
}

do_rerun() {
  local affected
  affected=$("$PY" -c "import json; print(','.join(json.load(open('$RES/probe_result.json'))['affected']))")
  echo "affected: $affected"
  [ -z "$affected" ] && return 0
  for u in csi300 csi800; do
    OUT="$RUNS" MODELS="$affected" GPUS="$GPUS" bash rsi_engine/xmarket/run_formal.sh "$u" Y2016 Y2017 Y2018 Y2019 Y2020 Y2021 Y2022 Y2023 Y2024
  done
  local i=0 gpus=(${GPUS//,/ })
  for m in ${affected//,/ }; do
    case "$m" in gru|master|cmrnet) ;; *) continue ;; esac
    for o in Y2022 Y2023 Y2024; do
      for s in 0 1 2023; do
        local out="$RUNS/csi300/$m/$o/seed_$s"
        [ -f "$out/result.json" ] && continue
        job "${gpus[$((i % ${#gpus[@]}))]}" "$m" csi300 "$o" "$s" "$out" & i=$((i + 1))
        if (( i % ${#gpus[@]} == 0 )); then wait; fi
      done
    done
  done
  wait
}

do_assemble() {
  local affected
  affected=$("$PY" -c "import json; print(','.join(json.load(open('$RES/probe_result.json'))['affected']))")
  "$PY" -m rsi_engine.xmarket.assemble_runs --affected "$affected" --main-runs "$MAIN" --pilot-runs "$PILOT" \
    --pub-runs "$RUNS" --out "$ASM"
}

do_analyze() {
  local args=(--runs "$ASM/formal" --pilot-runs "$ASM/pilot" --excluded "$RUNS/excluded.json")
  "$PY" -m rsi_engine.xmarket.check_runs "${args[@]}" > "$RES/check_runs.json"
  "$PY" -m rsi_engine.xmarket.analyze "${args[@]}" --out "$RES/analysis" --check-only > "$RES/check_only.json"
  "$PY" -m rsi_engine.xmarket.analyze "${args[@]}" --out "$RES/analysis" > "$RES/analyze_once.log" 2>&1
}

do_compare() {
  local affected
  affected=$("$PY" -c "import json; print(','.join(json.load(open('$RES/probe_result.json'))['affected']))")
  "$PY" -m rsi_engine.xmarket.compare_pubdata --main rsi_results/xmarket/formal_001 --pub "$RES/analysis" \
    --affected "$affected" --main-runs "$MAIN" --pilot-runs "$PILOT" --pub-runs "$RUNS" --out "$RES/compare.json"
}

case "${1:-}" in
  data) do_data ;; bundles) do_bundles ;; probe) do_probe ;; rerun) do_rerun ;; assemble) do_assemble ;;
  analyze) do_analyze ;; compare) do_compare ;;
  *) echo "usage: $0 {data|bundles|probe|rerun|assemble|analyze|compare}"; exit 2 ;;
esac
