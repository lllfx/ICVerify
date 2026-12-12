#!/usr/bin/env bash
# Post-hoc MASTER beta=2 check: assemble, checks, the single frozen analysis run, report (plan POSTHOC_MASTER_BETA2).
set -euo pipefail
cd /data/MASTER_copy
[ "$(git branch --show-current)" = master_beta2 ]
PY=/root/mambaforge/envs/mamba_qlib_26/bin/python
ASM=rsi_runs/xmarket/master_beta2_assembled
RES=rsi_results/xmarket/master_beta2_001
mkdir -p "$RES"
"$PY" -m rsi_engine.xmarket.posthoc_master_beta2 assemble --main-runs rsi_runs/xmarket/formal_001 \
  --pilot-runs rsi_runs/aprime/pilot_001 --beta2-runs rsi_runs/xmarket/master_beta2_001 --out "$ASM"
ARGS=(--runs "$ASM/formal" --pilot-runs "$ASM/pilot" --excluded rsi_runs/xmarket/master_beta2_001/excluded.json)
"$PY" -m rsi_engine.xmarket.check_runs "${ARGS[@]}" > "$RES/check_runs.json"
"$PY" -m rsi_engine.xmarket.analyze "${ARGS[@]}" --out "$RES/analysis" --check-only > "$RES/check_only.json"
"$PY" -m rsi_engine.xmarket.analyze "${ARGS[@]}" --out "$RES/analysis" > "$RES/analyze_once.log" 2>&1
"$PY" -m rsi_engine.xmarket.posthoc_master_beta2 report --main rsi_results/xmarket/formal_001 --new "$RES/analysis" \
  --out "$RES/report.json"
echo DONE
