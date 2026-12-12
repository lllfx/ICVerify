"""Export the per-run daily IC of the ICVerify study into one compact table.

Reads every formal run   <runs>/<universe>/<model>/<origin>/seed_<s>/result.json
and every reused pilot run <pilot-runs>/<model>/<T1|T2|T3>/seed_<s>/result.json (CSI300 Y2022-Y2024, the runs that
rsi_engine.xmarket.origins.reused() selects), and writes, for every rule and for the TEST and P_stop blocks, one row
per trading day:

    universe, model, rule, origin, seed, source, block, date, daily_ic

The table contains only daily cross-sectional IC values (Pearson correlation of predictions with raw labels) (one number per run and day).  It contains no per-stock
prediction, no feature, no label and no price.  A second file, runs.csv, lists one row per run with the sha256 of its
result.json and of the data bundle manifest it was trained on, the selected epoch / boosting round, the training
seconds, the P_stop mean IC and the time-forcing outcome of the analysis rule (the two fields the frozen stopping
check rsi_engine/xmarket/check_runs.py reads).  scripts/results_from_daily_ic.py turns both files back into the
result.json layout that rsi_engine/xmarket/analyze.py and check_runs.py read, so the frozen analysis can be rerun
without retraining.

Usage:
  python scripts/export_daily_ic.py --runs rsi_runs/xmarket/formal_001 --pilot-runs rsi_runs/aprime/pilot_001 \
      --out data/daily_ic
Writes <out>/daily_ic.csv.gz, <out>/daily_ic.parquet (if pyarrow is available), <out>/runs.csv, <out>/SHA256SUMS.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from rsi_engine.xmarket import origins as O  # noqa: E402

BLOCKS = ("TEST", "P_stop")
COLUMNS = ("universe", "model", "rule", "origin", "seed", "source", "block", "date", "daily_ic")
RUN_COLUMNS = ("universe", "model", "origin", "seed", "source", "rules", "selected", "seconds", "result_json_sha256",
               "bundle_manifest_sha256", "test_days", "p_stop_days", "p_stop_mean_ic", "time_forcing_passed")
LEGACY_TO_ORIGIN = {v: k for k, v in O.LEGACY.items()}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runs(formal, pilot):
    """(universe, model, origin, seed, source, path) of every run, sorted."""
    out = []
    for p in sorted(formal.glob("*/*/*/seed_*/result.json")):
        u, m, o, s = p.parts[-5], p.parts[-4], p.parts[-3], int(p.parts[-2][5:])
        out.append((u, m, o, s, "formal", p))
    for p in sorted(pilot.glob("*/*/seed_*/result.json")):
        m, t, s = p.parts[-4], p.parts[-3], int(p.parts[-2][5:])
        o = LEGACY_TO_ORIGIN.get(t)
        if o is not None and O.reused("csi300", o, m, s):
            out.append(("csi300", m, o, s, "pilot", p))
    keys = [r[:4] for r in out]
    if len(keys) != len(set(keys)):
        raise SystemExit("a (universe, model, origin, seed) appears both as a formal and as a pilot run")
    return sorted(out, key=lambda r: r[:4])


def selected(sel):
    for k in ("selected_epoch", "best_iteration"):
        if k in sel:
            return sel[k]
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--pilot-runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, index = [], []
    for u, m, o, s, source, path in runs(args.runs, args.pilot_runs):
        r = json.loads(path.read_text())
        if r.get("model") != m or r.get("seed") != s:
            raise SystemExit("result.json does not match its path: %s" % path)
        days = {}
        for rule, rec in sorted(r["rules"].items()):
            for b in BLOCKS:
                sc = rec["scores"].get(b)
                if sc is None:
                    continue
                if len(sc["dates"]) != len(sc["daily_ic"]):
                    raise SystemExit("dates and daily_ic differ in length: %s %s %s" % (path, rule, b))
                days[b] = len(sc["dates"])
                rows.extend((u, m, rule, o, s, source, b, d, ic) for d, ic in zip(sc["dates"], sc["daily_ic"]))
        main_rule = "orig" if m == "master" else "main"  # the analysis rule (rsi_engine/xmarket/analyze.py, RULES)
        rec = r["rules"][main_rule]
        tf = rec["selection"].get("time_forcing") if m == "master" else rec.get("time_forcing")
        index.append((u, m, o, s, source, "|".join(sorted(r["rules"])),
                      selected(rec["selection"]), round(float(r.get("seconds", 0.0)), 1),
                      sha256(path), r.get("bundle_manifest_sha256", ""), days.get("TEST", 0), days.get("P_stop", 0),
                      repr(float(rec["scores"]["P_stop"]["mean_ic"])), "" if tf is None else bool(tf["passed"])))
    with open(args.out / "daily_ic.csv.gz", "wb") as raw, \
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="utf-8", newline="") as f:  # mtime=0: byte-reproducible output
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        for row in rows:
            w.writerow(row[:-1] + ("" if row[-1] is None else repr(float(row[-1])),))
    with (args.out / "runs.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(RUN_COLUMNS)
        w.writerows(index)
    written = ["daily_ic.csv.gz", "runs.csv"]
    try:
        import pandas as pd
        df = pd.DataFrame(rows, columns=COLUMNS)
        df["seed"] = df["seed"].astype("int32")
        df["daily_ic"] = df["daily_ic"].astype("float64")
        df.to_parquet(args.out / "daily_ic.parquet", index=False, compression="zstd")
        written.append("daily_ic.parquet")
    except Exception as e:  # pyarrow missing: the CSV is the canonical file
        print("parquet not written: %s" % e, file=sys.stderr)
    with (args.out / "SHA256SUMS").open("w") as f:
        for name in written:
            f.write("%s  %s\n" % (sha256(args.out / name), name))
    gpu_seconds = sum(r[7] for r in index if not r[1].startswith("lgbm"))
    print(json.dumps({"runs": len(index), "formal": sum(r[4] == "formal" for r in index),
                      "pilot": sum(r[4] == "pilot" for r in index), "rows": len(rows),
                      "neural_train_seconds": round(gpu_seconds), "all_train_seconds": round(sum(r[7] for r in index)),
                      "files": written}))


if __name__ == "__main__":
    main()
