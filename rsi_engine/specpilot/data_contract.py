#!/usr/bin/env python3
"""Metadata-only contract generation and preflight; never unpickles data or imports models."""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
from datetime import date

ROOT = Path(__file__).resolve().parents[2]
PAPER = "AAAI27_Code_and_Data_Supplement_20260729"
AUDIT = "rsi_results/specpilot_parallel_001/d3_adaptive_residual_design/parent_provenance_audit"
PROTOCOL = "rsi_docs/specpilot_v1/protocol.json"
BASE_NAMES = ("P_fit", "P_stop", "A", "B", "C")
ACTIVE_NAMES = ("P_fit", "P_stop", "A_fit", "A_probe", "B_fit", "B_select", "C")
QLIB_ROOT = PAPER + "/third_party/qlib/qlib"
QLIB_REQUIRED = ("__init__.py", "data/dataset/__init__.py", "data/dataset/handler.py",
                 "data/dataset/processor.py", "contrib/data/handler.py", "data/dataset/loader.py")


class ContractError(ValueError):
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def content_hash(obj, hash_key="contract_sha256"):
    obj = {k: v for k, v in obj.items() if k != hash_key}
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write_new_json(path, obj):
    """Publish complete JSON atomically without overwriting an existing attempt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                         encoding="utf-8") as stream:
            tmp = Path(stream.name)
            json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def read_calendar(path):
    days = [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]
    for day in days:
        if date.fromisoformat(day).isoformat() != day:
            raise ContractError("Calendar must use ISO dates")
    if not days or days != sorted(set(days)):
        raise ContractError("Calendar must be nonempty, sorted and unique")
    return days


def label_end(calendar, day, horizon):
    pos = bisect.bisect_left(calendar, day)
    if pos == len(calendar) or calendar[pos] != day or pos + horizon >= len(calendar):
        raise ContractError("Missing calendar date or forward-label coverage: " + day)
    return calendar[pos + horizon]


def split_inner(days, calendar, fraction, horizon):
    cut = round(len(days) * fraction)
    if not 0 < cut < len(days):
        raise ContractError("Inner split has an empty block")
    boundary = days[cut]
    previous = [d for d in days[:cut] if label_end(calendar, d, horizon) < boundary]
    removed = [d for d in days[:cut] if d not in previous]
    if not previous:
        raise ContractError("Inner fit block is empty after purge")
    return previous, days[cut:], removed


def describe(days, counts):
    return {"first": days[0], "last": days[-1], "days": len(days),
            "reference_rows": sum(counts[d] for d in days), "dates": days}


def fingerprint(root, relative):
    p = Path(root) / relative
    return {"path": relative, "sha256": sha256(p)}


def qlib_snapshot(root):
    base = Path(root) / QLIB_ROOT
    missing = [p for p in QLIB_REQUIRED if not (base / p).is_file()]
    if missing:
        raise ContractError("Missing pinned Qlib execution sources: " + ", ".join(missing))
    files = []
    for path in sorted(base.rglob("*")):
        if path.is_file() and path.suffix in (".py", ".so"):
            files.append({"path": str(path.relative_to(base)), "sha256": sha256(path)})
    return {"root": QLIB_ROOT, "files": files, "sha256": content_hash({"files": files})}


def build_contract(root, provider):
    root, provider = Path(root).resolve(), Path(provider).resolve()
    protocol = json.loads((root / PROTOCOL).read_text())
    calendar_path = provider / "calendars/day.txt"
    calendar = read_calendar(calendar_path)
    original = json.loads((root / AUDIT / "pabc_split_plan.json").read_text())
    with (root / AUDIT / "pabc_cross_section_counts.csv").open() as stream:
        records = list(csv.DictReader(stream))
    counts = {}
    for row in records:
        day = row["date"]
        if day in counts or int(row["rows"]) <= 0 or int(row["duplicate_instruments"]) != 0:
            raise ContractError("Invalid or duplicate date/instrument audit record")
        if int(row["rows"]) != int(row["unique_instruments"]):
            raise ContractError("Reference audit has duplicate instruments")
        counts[day] = int(row["rows"])
    if list(counts) != sorted(counts):
        raise ContractError("Reference dates are not sorted")
    blocks = {}
    for name in BASE_NAMES:
        bounds = original["blocks"][name]
        days = [d for d in counts if bounds["first"] <= d <= bounds["last"]]
        if len(days) != bounds["days"] or sum(counts[d] for d in days) != bounds["rows"]:
            raise ContractError("Reference audit does not match split plan: " + name)
        blocks[name] = describe(days, counts)
    purges = {}
    for name, fit, probe in [("A", "A_fit", "A_probe"), ("B", "B_fit", "B_select")]:
        left, right, removed = split_inner(blocks[name]["dates"], calendar,
                                           protocol["data"]["inner_fit_fraction"],
                                           protocol["data"]["forward_sessions"])
        blocks[fit], blocks[probe] = describe(left, counts), describe(right, counts)
        purges[name] = removed
    files = [PROTOCOL, "rsi_docs/specpilot_v1/EXECUTION_PROTOCOL.md", AUDIT + "/pabc_split_plan.json", AUDIT + "/pabc_cross_section_counts.csv",
             PAPER + "/configs/paper_final_hyperparameters.yaml",
             PAPER + "/workflow_config_master_Alpha158_2010-2025.yaml",
             PAPER + "/src/DownGate_static.py", PAPER + "/src/DownGate.py",
             PAPER + "/base_model_qlib.py", PAPER + "/qlib_ext/MASTERTSDatasetH_close.py",
             PAPER + "/qlib_ext/SpecPilotPOnlyDataset.py",
             "rsi_engine/specpilot/data_contract.py", "rsi_engine/specpilot/build_p_only_data.py"]
    contract = {
        "schema_version": 1, "protocol_id": protocol["protocol_id"], "protocol": protocol,
        "provider": str(provider), "provider_metadata": {
            "calendar": {"relative_path": "calendars/day.txt", "sha256": sha256(calendar_path)},
            "universe": {"relative_path": "instruments/csi300.txt",
                         "sha256": sha256(provider / "instruments/csi300.txt")}},
        "sources": [fingerprint(root, p) for p in files], "qlib_source_tree": qlib_snapshot(root), "blocks": blocks,
        "inner_purged_dates": purges,
        "preprocessing": {"stock_fit": [blocks["P_fit"]["first"], blocks["P_fit"]["last"]],
                          "market_fit": [blocks["P_fit"]["first"], blocks["P_fit"]["last"]],
                          "close_normalized": False, "old_sampler_reuse": False},
        "parent_fit_context": {"data_key": "learn", "history_data_key": "infer", "label_filter_scope": "endpoints_only",
                               "trim_label_tails": 0.025, "trim_before_forward": True,
                               "zscore_after_trim": True},
        "frozen_inference_context": {"data_key": "infer", "full_date_features": True,
                                     "label_filter_before_forward": False,
                                     "dropout": False, "buffers_mutable": False},
        "scoring": {"mask_source": "data_and_label_only", "candidate_nonfinite": "fail",
                    "constant_prediction": "fail", "candidate_row_drop": False},
        "stage_access": {"parent_build": ["P_fit", "P_stop"],
                         "parent_fit": ["P_fit", "P_stop"],
                         "residual_diagnosis": ["A_fit", "A_probe"],
                         "controller_fit": ["B_fit"], "development_score": ["B_select"],
                         "internal_C": [], "final": []},
        "readiness": {"metadata_only": True, "samplers_built": False,
                      "training_ready": False, "provider_feature_snapshot_verified": False},
        "notes": ["Reference row counts are not new sampler validation.",
                  "Metadata hashes do not establish point-in-time universe correctness.",
                  "Contract and stage checks are not an OS execution sandbox."]}
    contract["contract_sha256"] = content_hash(contract)
    validate_contract(contract, calendar)
    return contract


def validate_contract(c, calendar):
    if c.get("contract_sha256") != content_hash(c):
        raise ContractError("Contract hash mismatch")
    if c.get("schema_version") != 1:
        raise ContractError("Unsupported contract schema")
    p = c["protocol"]
    if (p["data"]["forward_sessions"] != 5 or p["data"]["lookback"] != 20
            or p["data"]["label"] != "Ref($close, -5) / Ref($close, -1) - 1"):
        raise ContractError("Unsupported target or lookback")
    if p["evaluation"]["C_access_enabled"] or p["evaluation"]["final_access_enabled"]:
        raise ContractError("Holdout access is not enabled in this protocol")
    if p["lifecycle"]["generated_code_enabled"] or p["lifecycle"]["training_enabled_by_this_protocol_file"]:
        raise ContractError("Protocol cannot authorize executable search or training")
    b = c["blocks"]
    for name in (*BASE_NAMES, "A_fit", "A_probe", "B_fit", "B_select"):
        x = b[name]
        days = x["dates"]
        if not days or days != sorted(set(days)) or len(days) != x["days"]:
            raise ContractError("Invalid date list: " + name)
        if x["first"] != days[0] or x["last"] != days[-1]:
            raise ContractError("Date endpoints inconsistent: " + name)
        for day in days:
            label_end(calendar, day, 5)
    for left, right in zip(ACTIVE_NAMES, ACTIVE_NAMES[1:]):
        if label_end(calendar, b[left]["last"], 5) >= b[right]["first"]:
            raise ContractError("Forward label crosses boundary: " + left + " -> " + right)
    for outer, fit, probe in [("A", "A_fit", "A_probe"), ("B", "B_fit", "B_select")]:
        a, z, removed = split_inner(b[outer]["dates"], calendar, p["data"]["inner_fit_fraction"], 5)
        if b[fit]["dates"] != a or b[probe]["dates"] != z or c["inner_purged_dates"][outer] != removed:
            raise ContractError("Inner split or purge differs from frozen rule: " + outer)
    fit_range = [b["P_fit"]["first"], b["P_fit"]["last"]]
    if c["preprocessing"] != {"stock_fit": fit_range, "market_fit": fit_range,
                              "close_normalized": False, "old_sampler_reuse": False}:
        raise ContractError("Preprocessing must fit P_fit only; old sampler reuse forbidden")
    if c["stage_access"] != {"parent_build": ["P_fit", "P_stop"],
                             "parent_fit": ["P_fit", "P_stop"],
                             "residual_diagnosis": ["A_fit", "A_probe"],
                             "controller_fit": ["B_fit"], "development_score": ["B_select"],
                             "internal_C": [], "final": []}:
        raise ContractError("Stage access differs from frozen allowlist")
    if c["parent_fit_context"] != {"data_key": "learn", "history_data_key": "infer", "label_filter_scope": "endpoints_only",
                                   "trim_label_tails": 0.025, "trim_before_forward": True,
                                   "zscore_after_trim": True}:
        raise ContractError("Parent training context mismatch")
    if c["frozen_inference_context"] != {"data_key": "infer", "full_date_features": True,
                                         "label_filter_before_forward": False,
                                         "dropout": False, "buffers_mutable": False}:
        raise ContractError("Frozen inference context mismatch")
    if c["scoring"] != {"mask_source": "data_and_label_only", "candidate_nonfinite": "fail",
                        "constant_prediction": "fail", "candidate_row_drop": False}:
        raise ContractError("Scoring cannot change rows based on candidate output")
    return True


def check_sources(c, root):
    root = Path(root).resolve()
    # Pin the embedded protocol to the separately frozen repository protocol.
    if c["protocol"] != json.loads((root / PROTOCOL).read_text()):
        raise ContractError("Embedded protocol differs from frozen protocol.json")
    required = {PROTOCOL, "rsi_docs/specpilot_v1/EXECUTION_PROTOCOL.md", AUDIT + "/pabc_split_plan.json", AUDIT + "/pabc_cross_section_counts.csv",
                PAPER + "/configs/paper_final_hyperparameters.yaml",
                PAPER + "/workflow_config_master_Alpha158_2010-2025.yaml",
                PAPER + "/src/DownGate_static.py", PAPER + "/src/DownGate.py",
                PAPER + "/base_model_qlib.py", PAPER + "/qlib_ext/MASTERTSDatasetH_close.py",
                PAPER + "/qlib_ext/SpecPilotPOnlyDataset.py",
                "rsi_engine/specpilot/data_contract.py", "rsi_engine/specpilot/build_p_only_data.py"}
    if {x["path"] for x in c["sources"]} != required or len(c["sources"]) != len(required):
        raise ContractError("Missing or duplicate pinned source identities")
    if set(c["provider_metadata"]) != {"calendar", "universe"}:
        raise ContractError("Missing provider metadata identities")
    if c["provider_metadata"]["calendar"]["relative_path"] != "calendars/day.txt" or c["provider_metadata"]["universe"]["relative_path"] != "instruments/csi300.txt":
        raise ContractError("Provider metadata paths differ from allowlist")
    for entry in c["sources"]:
        path = (root / entry["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != entry["sha256"]:
            raise ContractError("Repository source changed or escaped root: " + entry["path"])
    for entry in c["provider_metadata"].values():
        path = Path(c["provider"]) / entry["relative_path"]
        if sha256(path) != entry["sha256"]:
            raise ContractError("Provider metadata changed: " + str(path))


def preflight(c, root=ROOT):
    calendar = read_calendar(Path(c["provider"]) / "calendars/day.txt")
    validate_contract(c, calendar)
    check_sources(c, root)
    # A self-hash proves integrity, not conformance to the pinned historical audit.
    # Rebuild canonical metadata to reject rehashed changes to training/split dates.
    expected = build_contract(root, c["provider"])
    if c != expected:
        raise ContractError("Contract differs from canonical pinned audit or Qlib source tree")
    return {"status": "metadata_valid_data_rebuild_required", "contract_sha256": c["contract_sha256"],
            "checks": {"source_hashes": "pass", "preprocessing_P_fit_only": "pass",
                       "forward_label_boundaries": "pass", "inner_splits": "pass",
                       "stage_allowlists": "pass", "fixed_scoring_policy": "pass"},
            "training_ready": False, "samplers_loaded": False, "checkpoints_loaded": False,
            "training_performed": False, "test_sampler_accessed": False,
            "remaining_gates": ["rebuild_raw_provider_with_P_fit_only_processors",
                                "fingerprint_raw_feature_snapshot_and_fitted_processors",
                                "audit_actual_sampler_rows_labels_and_input_shapes",
                                "establish_protected_common_evaluator_and_parent_probe"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--provider", type=Path, required=True)
    create.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("check")
    check.add_argument("--contract", type=Path, required=True)
    check.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "create":
            c = build_contract(ROOT, args.provider)
            write_new_json(args.out, c)
            result = {"status": "contract_created", "path": str(args.out),
                      "contract_sha256": c["contract_sha256"], "training_ready": False}
        else:
            result = preflight(json.loads(args.contract.read_text()))
            if args.out:
                write_new_json(args.out, result)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ContractError, KeyError, ValueError, OSError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc), "training_ready": False}))
        raise SystemExit(2)


if __name__ == "__main__":
    main()
