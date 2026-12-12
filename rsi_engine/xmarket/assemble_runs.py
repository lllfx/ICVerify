"""Assemble the analysis input of the public-data replication (XMARKET_PREREG_v1, addendum P, section 5).

Writes two trees of symbolic links in the main study's layout, so that the frozen analyze.py reads them unchanged:
<out>/formal/<universe>/<model>/<origin>/seed_<s>/result.json for the cells the main study trained, and
<out>/pilot/<model>/<T>/seed_<s>/result.json for the cells it reused from the pilot (origins.reused).  Models judged
affected by the probe point to the replication runs (<pub-runs>/<universe>/<model>/<origin>/seed_<s>, the reused
cells included); the others point to the main study's runs.
Then: python -m rsi_engine.xmarket.analyze --runs <out>/formal --pilot-runs <out>/pilot --out ...
Usage: python -m rsi_engine.xmarket.assemble_runs --affected master --main-runs rsi_runs/xmarket/formal_001 \
         --pilot-runs rsi_runs/aprime/pilot_001 --pub-runs rsi_runs/xmarket/pubdata_001 --out rsi_runs/xmarket/pubdata_assembled
"""
from __future__ import annotations

import argparse
from pathlib import Path

from rsi_engine.xmarket import origins as O, probe_compare as PC

MODELS = PC.ARMS


def assemble(main_runs, pilot_runs, pub_runs, affected, out, universes=O.UNIVERSES, origins=tuple(O.ORIGINS),
             seeds=O.SEEDS, models=MODELS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    n = 0
    for u in universes:
        for m in models:
            for o in origins:
                for s in seeds:
                    if m in affected:
                        target = Path(pub_runs) / u / m / o / ("seed_%d" % s) / "result.json"
                    else:
                        target = PC.main_path(main_runs, pilot_runs, u, m, o, s)
                    if O.reused(u, o, m, s):
                        link = out / "pilot" / m / O.LEGACY[o] / ("seed_%d" % s) / "result.json"
                    else:
                        link = out / "formal" / u / m / o / ("seed_%d" % s) / "result.json"
                    link.parent.mkdir(parents=True, exist_ok=True)
                    link.symlink_to(Path(target).resolve(strict=False))
                    n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--affected", required=True, help="comma list from probe_compare (may be empty)")
    for k in ("main-runs", "pilot-runs", "pub-runs", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    a = ap.parse_args()
    affected = tuple(x for x in a.affected.split(",") if x)
    print(assemble(a.main_runs, a.pilot_runs, a.pub_runs, affected, a.out), "links")


if __name__ == "__main__":
    main()
