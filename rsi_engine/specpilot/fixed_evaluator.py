"""Fixed data/label scoring rows, shared by parent and future residual arms.

The CLI is a separate, source-pinned scoring process for fixed trusted code.
It is not an OS security boundary against arbitrary code running as this user.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from rsi_engine.specpilot.data_contract import ContractError, sha256, write_new_json


def row_hash(index):
    digest = hashlib.sha256()
    for day, instrument in index:
        digest.update((str(day) + "\t" + str(instrument) + "\n").encode())
    return digest.hexdigest()


def daily_positions(index):
    if list(index.names) != ["datetime", "instrument"] or index.has_duplicates or not index.is_monotonic_increasing:
        raise ContractError("Scoring index must be unique and sorted by datetime/instrument")
    if len(index) == 0:
        raise ContractError("Empty scoring reference")
    values = index.get_level_values("datetime")
    cuts = np.flatnonzero(np.r_[True, values[1:] != values[:-1], True])
    return [(str(values[lo])[:10], np.arange(lo, hi)) for lo, hi in zip(cuts[:-1], cuts[1:])]


class FixedReference:
    def __init__(self, index, labels, minimum_rows=3):
        self.index = index.copy()
        self.labels = np.asarray(labels, dtype=np.float64).copy()
        if self.labels.shape != (len(index),):
            raise ContractError("Reference label shape differs from index")
        self.groups = daily_positions(index)
        self.mask = np.isfinite(self.labels)
        self.minimum_rows = int(minimum_rows)
        if self.minimum_rows < 3:
            raise ContractError("At least three scoring rows per date are required")
        for day, positions in self.groups:
            target = self.labels[positions][self.mask[positions]]
            if len(target) < self.minimum_rows or np.std(target, ddof=1) == 0:
                raise ContractError("Invalid data/label scoring reference on " + day)
        self.labels.setflags(write=False)
        self.mask.setflags(write=False)
        self.scoring_rows_sha256 = row_hash(index[self.mask])

    def subset(self, dates):
        dates = list(dates)
        wanted = set(dates)
        selected_groups = [(day, p) for day, p in self.groups if day in wanted]
        if (not dates or len(wanted) != len(dates)
                or [day for day, _ in selected_groups] != dates):
            raise ContractError("Scoring subset must use fixed dates in canonical order")
        selected = np.concatenate([positions for _, positions in selected_groups])
        return FixedReference(self.index[selected], self.labels[selected], self.minimum_rows)

    def score(self, index, predictions):
        if not index.equals(self.index):
            raise ContractError("Prediction rows/order differ from fixed full cross-section")
        pred = np.asarray(predictions, dtype=np.float64)
        if pred.shape != self.labels.shape:
            raise ContractError("Prediction shape differs from reference")
        if not np.isfinite(pred[self.mask]).all():
            raise ContractError("Nonfinite prediction on a fixed scoring row")
        daily = []
        for day, positions in self.groups:
            positions = positions[self.mask[positions]]
            x, y = pred[positions], self.labels[positions]
            if np.std(x, ddof=1) == 0:
                raise ContractError("Constant prediction on " + day)
            ic = float(np.corrcoef(x, y)[0, 1])
            rx = pd.Series(x).rank(method="average").to_numpy()
            ry = pd.Series(y).rank(method="average").to_numpy()
            rankic = float(np.corrcoef(rx, ry)[0, 1])
            if not np.isfinite([ic, rankic]).all():
                raise ContractError("Undefined daily score on " + day)
            daily.append({"date": day, "rows": len(positions), "IC": ic, "RankIC": rankic})
        return {"IC": float(np.mean([d["IC"] for d in daily])),
                "RankIC": float(np.mean([d["RankIC"] for d in daily])),
                "daily": daily, "date_weighting": "equal", "scoring_rows_sha256": self.scoring_rows_sha256}

    def save(self, path):
        write_new_json(path, {"schema_version": 1, "minimum_rows": self.minimum_rows,
                              "rows": [[str(d), str(i), float(y) if np.isfinite(y) else None]
                                       for (d, i), y in zip(self.index, self.labels)],
                              "scoring_rows_sha256": self.scoring_rows_sha256})

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        index = pd.MultiIndex.from_tuples([(pd.Timestamp(d), i) for d, i, _ in data["rows"]], names=["datetime", "instrument"])
        result = cls(index, [np.nan if y is None else y for _, _, y in data["rows"]], data["minimum_rows"])
        if result.scoring_rows_sha256 != data["scoring_rows_sha256"]:
            raise ContractError("Scoring reference row hash differs")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.reference) != args.reference_sha256:
        raise ContractError("Scoring reference changed")
    ref = FixedReference.load(args.reference)
    frame = pd.read_csv(args.predictions, dtype={"instrument": str})
    if list(frame.columns) != ["datetime", "instrument", "prediction"]:
        raise ContractError("Prediction cache columns differ")
    index = pd.MultiIndex.from_arrays([pd.to_datetime(frame.datetime), frame.instrument], names=["datetime", "instrument"])
    result = ref.score(index, frame.prediction.to_numpy())
    result["reference_sha256"] = args.reference_sha256
    result["predictions_sha256"] = sha256(args.predictions)
    result["evaluator_sha256"] = sha256(Path(__file__))
    write_new_json(args.out, result)


if __name__ == "__main__":
    main()
