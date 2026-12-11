#!/usr/bin/env bash
# Formal runs of the cross-market study, one origin at a time (XMARKET_PREREG_v1, section 4; plan Task 5).
#
# Usage: bash rsi_engine/xmarket/run_formal.sh <universe> <origin>...
#   env OUT     output root (default rsi_runs/xmarket/formal_001)
#   env GPUS    allowed GPUs (default 0,1,2,3,4,5,6,7), one job per GPU
#   env MODELS  optional comma list passed to run_queue --models (dry runs only)
#
# Per origin: clear every /dev/shm/xmarket_* cache, build this origin's P_fit cache, run the queue, rerun each failed
# job once (its first log is kept as seed_<s>.fail1.log), record jobs that failed twice in <OUT>/excluded.json
# ({universe: [model]}; analyze.py leaves that model out of the universe), delete the cache, append a line to
# <OUT>/progress.log.  A LightGBM run (lgbm, lgbm_lr005, lgbm_pilot) that fails twice is never excluded: the driver
# stops with exit code 1 and the author decides (prereg sections 4 and 9).  Only the existence of result.json is
# checked; no score is read.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
PY=/root/mambaforge/envs/mamba_qlib_26/bin/python
OUT="${OUT:-rsi_runs/xmarket/formal_001}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
U="$1"; shift
mkdir -p "$OUT/$U"
EXTRA=()
if [ -n "${MODELS:-}" ]; then EXTRA=(--models "$MODELS"); fi

failed_jobs() {  # "<model> <origin> <seed>" for every log without a result.json
  local o="$1"
  find "$OUT/$U" -path "*/$o/seed_*.log" ! -name "*.fail1.log" 2>/dev/null | while read -r log; do
    local dir="${log%.log}"
    if [ ! -f "$dir/result.json" ]; then
      local m; m="$(basename "$(dirname "$(dirname "$log")")")"
      echo "$m $o $(basename "$dir" | sed 's/seed_//')"
    fi
  done
}

run_queue() {
  "$PY" -m rsi_engine.xmarket.run_queue --universe "$U" --origins "$1" --out "$OUT" --gpus "$GPUS" --slots 1 \
    --fit-cache "${EXTRA[@]}"
}

for O in "$@"; do
  t0=$(date +%s)
  rm -rf /dev/shm/xmarket_*
  BUNDLE="$("$PY" -c "from rsi_engine.xmarket import origins as O; print(O.bundle_dir('$U', '$O'))")"
  CACHE="/dev/shm/xmarket_${U}_${O}"
  E3S_DATA="$BUNDLE" XARCH_FIT_CACHE_DIR="$CACHE" "$PY" rsi_engine/xarch/fit_cache.py build \
    > "$OUT/$U/fit_cache_${O}.log" 2>&1
  test -f "$CACHE/meta.json"
  run_queue "$O"
  # one retry per failed job
  retried=0
  while read -r m o s; do
    [ -z "$m" ] && continue
    if [ -f "$OUT/$U/$m/$o/seed_$s.fail1.log" ]; then continue; fi
    mv "$OUT/$U/$m/$o/seed_$s.log" "$OUT/$U/$m/$o/seed_$s.fail1.log"
    rm -rf "$OUT/$U/$m/$o/seed_$s"
    retried=$((retried + 1))
  done < <(failed_jobs "$O")
  if [ "$retried" -gt 0 ]; then run_queue "$O"; fi
  failed=0
  reference_failed=""
  while read -r m o s; do
    [ -z "$m" ] && continue
    failed=$((failed + 1))
    case "$m" in
      lgbm*) reference_failed="$reference_failed $m/$o/seed_$s"; continue ;;  # never excluded: the author decides
    esac
    "$PY" - "$OUT/excluded.json" "$U" "$m" <<'PYEOF'
import json, sys
from pathlib import Path
p, u, m = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
d = json.loads(p.read_text()) if p.exists() else {}
if m not in d.setdefault(u, []):
    d[u].append(m)
p.write_text(json.dumps(d, indent=1))
PYEOF
  done < <(failed_jobs "$O")
  rm -rf "$CACHE"
  if [ -n "$reference_failed" ]; then
    echo "$(date '+%F %T') $U $O STOPPED: LightGBM reference failed twice:$reference_failed (prereg section 9)" \
      >> "$OUT/progress.log"
    exit 1
  fi
  done_n=$(find "$OUT/$U" -path "*/$O/seed_*/result.json" | wc -l)
  echo "$(date '+%F %T') $U $O results=$done_n retried=$retried failed_twice=$failed seconds=$(( $(date +%s) - t0 ))" \
    >> "$OUT/progress.log"
done
