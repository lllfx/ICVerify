"""Shared in-memory cache of the P_fit training batches, built once with many processes.

The training loop spends about a quarter of each step in TSDataSampler.__getitem__.  This module evaluates
sampler[positions] for every training day once (exactly as struct_lib.train does) in a process pool, stores the float32
result in one file under /dev/shm, and serves later sampler[positions] calls from a read-only memory map.  The served
array equals torch.as_tensor(sampler[positions], dtype=float32) bit for bit, so training results do not change.
Build:  python fit_cache.py build [--workers 32]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("E3S_DATA", "/data/rsi_export/e3_struct_v3/evaluator")
os.environ.setdefault("E3S_PAPER", "/data/rsi_export/e3_struct/paper")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e3"))
import numpy as np
import struct_lib as S

CACHE = Path(os.environ.get("XARCH_FIT_CACHE_DIR", "/dev/shm/xarch_fit_cache"))  # one cache per data bundle
_W = {}


def _sampler():
    if "s" not in _W:
        S.paper_imports()
        _W["s"] = S.load_sampler("P_fit")
    return _W["s"]


def _fill(job):
    lo, hi, shape = job
    mm = np.memmap(CACHE / "P_fit.f32", dtype=np.float32, mode="r+", shape=shape)
    s = _sampler()
    for _, pos in S.daily_positions(s.get_index())[lo:hi]:
        mm[pos[0]:pos[-1] + 1] = np.asarray(s[pos], dtype=np.float32)
    mm.flush()
    return hi - lo


def build(workers):
    s = _sampler()
    index = s.get_index()
    days = S.daily_positions(index)
    shape = (len(index),) + np.asarray(s[days[0][1]]).shape[1:]
    CACHE.mkdir(exist_ok=True)
    np.memmap(CACHE / "P_fit.f32", dtype=np.float32, mode="w+", shape=shape).flush()
    step = -(-len(days) // workers)
    with ProcessPoolExecutor(workers) as ex:
        done = sum(ex.map(_fill, [(lo, min(lo + step, len(days)), shape) for lo in range(0, len(days), step)]))
    meta = {"shape": shape, "days": done, "sampler_sha256": hashlib.sha256((S.STRUCT / "P_fit_sampler.pkl").read_bytes()).hexdigest()}
    (CACHE / "meta.json").write_text(json.dumps(meta))
    print(json.dumps(meta))


class CachedSampler:
    """Stands in for the P_fit TSDataSampler in struct_lib.train: get_index() and sampler[day positions]."""

    def __init__(self, sampler):
        meta = json.loads((CACHE / "meta.json").read_text())
        if meta["sampler_sha256"] != hashlib.sha256((S.STRUCT / "P_fit_sampler.pkl").read_bytes()).hexdigest():
            raise RuntimeError("fit cache was built from another P_fit sampler")
        self._index = sampler.get_index()
        self._mm = np.memmap(CACHE / "P_fit.f32", dtype=np.float32, mode="r", shape=tuple(meta["shape"]))

    def get_index(self):
        return self._index

    def __getitem__(self, pos):
        pos = np.asarray(pos)
        if len(pos) and pos[-1] - pos[0] + 1 == len(pos):
            return self._mm[pos[0]:pos[-1] + 1]
        return self._mm[pos]


def install():
    """Route struct_lib.load_sampler("P_fit") to the cache (other blocks unchanged)."""
    original = S.load_sampler

    def load(name, zero_label=False):
        s = original(name, zero_label)
        return CachedSampler(s) if name == "P_fit" and not zero_label else s
    S.load_sampler = load


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("build",))
    ap.add_argument("--workers", type=int, default=32)
    build(ap.parse_args().workers)
