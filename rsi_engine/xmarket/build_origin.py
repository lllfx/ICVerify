"""Build one cross-market cell's data bundle (XMARKET_PREREG_v1, section 2); rsi_engine/aprime/build_origin.py with
the universe as a parameter and the nine origins of rsi_engine/xmarket/origins.py.  Changes from the pilot's builder:
the instruments of the stock, market and close handlers are --universe; the provider must list that universe; the
bundle of a CSI300 pilot origin (Y2022-Y2024) is never rebuilt, the pilot's own bundle is used; the recipe and the
manifest name this study; the recipe's CMR-Net structure (down_count, delays) is the universe's paper setting
(origins.CMR_STRUCTURE), the frozen v3 recipe being CSI300's.  Everything else is the pilot's code.

One Qlib dataset per origin (SpecPilotPOnlyDataset, Alpha158 + 63 market fields + close, 20-day lookback), with the
RobustZScoreNorm/Fillna processors fitted on the origin's P_fit range only; P_fit is the learning sampler (DK_L,
DropnaLabel), P_stop/TEST/EXT are full inference cross-sections (DK_I).  Every DK_I block is checked against the
handler: endpoint features and labels equal bit for bit.  Scoring references (fixed masks) are written before any
prediction exists.  The recipe is the frozen v3 parent recipe with this origin's split, no probe windows and no
excluded fitting days, so struct_lib / master_job train on the bundle unchanged (E3S_DATA=<bundle>).
Development provider only (ends 2025-06-30).  No model, no training.
Usage: python -m rsi_engine.xmarket.build_origin --universe csi800 --origin Y2016   (writes origins.bundle_dir)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import pickle
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "AAAI27_Code_and_Data_Supplement_20260729"
for p in (PAPER, PAPER / "third_party/qlib", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rsi_engine.xmarket import origins as O
from rsi_engine.specpilot.data_contract import ContractError, read_calendar, sha256, write_new_json
from rsi_engine.specpilot.build_p_only_data import provider_snapshot, validate_normalizer

V3_RECIPE = Path("/data/rsi_export/e3_struct_v3/evaluator/parent_recipe.json")


def dataset_config(origin, b, start, universe):
    blocks = [n for n in O.ORDER if n in b]
    end = b[blocks[-1]]["last"]
    fit = [b["P_fit"]["first"], b["P_fit"]["last"]]
    common = {"start_time": start, "end_time": end, "fit_start_time": fit[0], "fit_end_time": fit[1],
              "instruments": universe,
              "infer_processors": [{"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature", "clip_outlier": True}},
                                   {"class": "Fillna", "kwargs": {"fields_group": "feature"}}]}
    stock = copy.deepcopy(common)
    stock.update({"learn_processors": [{"class": "DropnaLabel"}], "label": [O.LABEL]})
    return {"class": "SpecPilotPOnlyDataset", "module_path": str(PAPER / "qlib_ext/SpecPilotPOnlyDataset.py"),
            "kwargs": {"handler": {"class": "Alpha158", "module_path": "qlib.contrib.data.handler", "kwargs": stock},
                       "segments": {n: [b[n]["first"], b[n]["last"]] for n in blocks}, "step_len": O.LOOKBACK,
                       "market_data_handler_config": copy.deepcopy(common),
                       "close_data_handler_config": {"start_time": start, "end_time": end, "instruments": universe,
                                                     "infer_processors": [{"class": "Fillna", "kwargs": {"fields_group": "feature"}}]}}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--universe", choices=O.UNIVERSES, required=True)
    ap.add_argument("--origin", choices=tuple(O.ORIGINS), required=True)
    ap.add_argument("--provider", type=Path, default=O.PROVIDER)
    args = ap.parse_args()
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "8")
    import numpy as np
    import qlib
    from qlib.utils import init_instance_by_config
    from qlib.data.dataset.handler import DataHandlerLP
    from rsi_engine.specpilot.fixed_evaluator import FixedReference, daily_positions, row_hash

    calendar = read_calendar(args.provider / "calendars/day.txt")
    if calendar[-1] > O.DEV_LAST:
        raise ContractError("provider extends past the development cutoff")
    b = O.blocks(args.origin, calendar)
    start = O.handler_start(args.origin, calendar)
    if args.universe == "csi300" and args.origin in O.LEGACY:
        raise ContractError("CSI300 %s is the pilot's %s bundle; it is not rebuilt" % (args.origin, O.LEGACY[args.origin]))
    listing = args.provider / "instruments" / (args.universe + ".txt")
    if not listing.exists():
        raise ContractError("provider has no instrument list for the universe: %s" % listing)
    out = O.bundle_dir(args.universe, args.origin).resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    cfg = dataset_config(args.origin, b, start, args.universe)
    names = list(cfg["kwargs"]["segments"])
    write_new_json(out / "blocks.json", {"universe": args.universe, "origin": args.origin, "handler_start": start, "blocks": b,
                                         "label": O.LABEL,
                                         "dataset_config": cfg})
    snapshot = provider_snapshot(str(args.provider), start, b[names[-1]]["last"])
    write_new_json(out / "provider_snapshot.json", snapshot)
    qlib.init(provider_uri=str(args.provider), region="cn", kernels=1, log_level="WARNING")
    dataset = init_instance_by_config(cfg)
    processors = {"stock": dataset.handler.infer_processors, "market": dataset.market_dataset.handler.infer_processors}
    for group, procs in processors.items():
        norms = [p for p in procs if type(p).__name__ == "RobustZScoreNorm"]
        if len(norms) != 1:
            raise ContractError("expected one fitted normalizer: " + group)
        validate_normalizer(norms[0], 158 if group == "stock" else 63, [b["P_fit"]["first"], b["P_fit"]["last"]], group)
    with (out / "processors.pkl").open("xb") as stream:
        pickle.dump(processors, stream, protocol=pickle.HIGHEST_PROTOCOL)
    infer = dataset.handler._infer
    record = {}
    for name in names:
        kind = DataHandlerLP.DK_L if name == "P_fit" else DataHandlerLP.DK_I
        sampler = dataset.prepare(name, col_set=["feature", "label"], data_key=kind)
        index = sampler.get_index()
        groups = daily_positions(index)
        if [d for d, _ in groups] != b[name]["dates"]:
            raise ContractError("date coverage differs from the origin blocks: " + name)
        labels = np.empty(len(index), dtype=np.float64)
        counts = []
        for day, pos in groups:
            batch = np.asarray(sampler[pos])
            if batch.shape != (len(pos), O.LOOKBACK, 223) or not np.isfinite(batch[:, :, :-1]).all():
                raise ContractError("invalid sampler batch on %s %s" % (name, day))
            labels[pos] = batch[:, -1, -1]
            if kind == DataHandlerLP.DK_I:
                if not np.array_equal(batch[:, -1, :158], infer.loc[index[pos], "feature"].to_numpy()):
                    raise ContractError("endpoint features differ from the handler: %s %s" % (name, day))
                if not np.array_equal(labels[pos], infer.loc[index[pos], "label"].to_numpy().reshape(-1), equal_nan=True):
                    raise ContractError("endpoint labels differ from the handler: %s %s" % (name, day))
            counts.append({"date": day, "rows": len(pos), "finite_labels": int(np.isfinite(labels[pos]).sum())})
        path = out / (name + "_sampler.pkl")
        with path.with_suffix(".pkl.partial").open("xb") as stream:
            pickle.dump(sampler, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.rename(path.with_suffix(".pkl.partial"), path)
        rec = {"sampler_sha256": sha256(path), "rows": len(index), "days": len(groups), "full_rows_sha256": row_hash(index),
               "data_key": "learn" if kind == DataHandlerLP.DK_L else "infer", "daily_counts": counts}
        if name != "P_fit":
            ref = FixedReference(index, labels)
            ref.save(out / (name + "_reference.json"))
            rec.update(reference_sha256=sha256(out / (name + "_reference.json")), scoring_rows_sha256=ref.scoring_rows_sha256)
        record[name] = rec
        del sampler
        print(json.dumps({"universe": args.universe, "origin": args.origin, "block": name, "rows": len(index), "days": len(groups)}), flush=True)
    if provider_snapshot(str(args.provider), start, b[names[-1]]["last"])["sha256"] != snapshot["sha256"]:
        raise ContractError("provider changed during the build")
    recipe = json.loads(V3_RECIPE.read_text())
    recipe["split"] = {n: [b[n]["first"], b[n]["last"]] for n in names}
    recipe["split"].update(universe=args.universe, origin=args.origin, decided="XMARKET_PREREG_v1 (freeze commit)")
    recipe["promotion_blocks"] = [n for n in names if n in ("TEST", "EXT")]
    recipe["probe_blocks"] = []
    recipe["fit_exclude"] = []
    recipe["parent"]["fit_block"], recipe["parent"]["selection_block"] = "P_fit", "P_stop"
    if {k: recipe["parent"][k] for k in ("down_count", "delays")} != O.CMR_STRUCTURE["csi300"]:
        raise ContractError("the v3 parent recipe is not CSI300's CMR-Net structure")
    recipe["parent"].update(copy.deepcopy(O.CMR_STRUCTURE[args.universe]))
    recipe["source_contract"] = "rsi_engine/xmarket/origins.py (cross-market confirmatory study)"
    recipe.pop("contract_sha256", None)
    write_new_json(out / "parent_recipe.json", recipe)
    write_new_json(out / "build_manifest.json", {
        "universe": args.universe, "origin": args.origin, "provider": str(args.provider), "provider_last_day": calendar[-1],
        "provider_snapshot_sha256": snapshot["sha256"], "processor_sha256": sha256(out / "processors.pkl"),
        "recipe_sha256": sha256(out / "parent_recipe.json"), "blocks_sha256": sha256(out / "blocks.json"), "segments": record,
        "sources": [{"path": str(Path(p).resolve().relative_to(ROOT)), "sha256": sha256(p)}
                    for p in (__file__, O.__file__, PAPER / "qlib_ext/SpecPilotPOnlyDataset.py")],
        "seconds": time.monotonic() - started, "training_performed": False})


if __name__ == "__main__":
    main()
