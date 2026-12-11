"""Structural-candidate harness for E3-S (shipped to the agent and evaluator containers).

A candidate is a Python file defining
    def build(base): ... -> torch.nn.Module          (an edit of the parent), or
    def build(current, net): ... -> torch.nn.Module  (an edit of the current system)
`net` is the CMR-Net parent network (DownGate_static) initialized exactly as
the frozen parent of the same seed; `current` is the system the edit applies to,
the parent followed by the earlier edits of a lineage (current is net at depth 0).  The returned module receives a day's full
cross-section x (N x 20 x 222) and returns N scores.  It must keep every parent
parameter unchanged, start from the parent's function (new structure joins
through zero-initialized paths), and add at most MAX_EXTRA_PARAMS parameters.

The training recipe belongs to the harness and reproduces the frozen parents
bit for bit (parent_runner.worker / seed_noise_probe); see the E3 protocol,
section 13.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import random
import sys
import time
import types

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd

PAPER = Path(os.environ.get("E3S_PAPER", "/home/agent/paper"))
STRUCT = Path(os.environ.get("E3S_DATA", "/home/agent/data/struct"))
MAX_EXTRA_PARAMS = 2_000_000
# Framework-owned training-recipe variants (never set by candidate code; 2026-11-12, recipe-noise calibration):
#   ""            the parent recipe, unchanged;
#   full_context  label trimming becomes a loss weight: every stock of the day stays in the forward pass (cross-stock
#                 attention sees the full cross-section, as at inference) and the trimmed stocks get weight 0;
#   label_jitter  class-A null: the parent recipe with the raw training label perturbed by 1e-3 of its daily SD
#                 (fixed generator per seed), which changes the optimisation path but not the intended function;
#   data_order    divergence-matched null: the parent recipe with a different, fixed order of training days in every
#                 epoch (numpy RandomState(20000 + seed)); initialisation and labels unchanged;
#   ic_loss       action 1: daily loss MSE + IC_LOSS_LAMBDA * (1 - Pearson corr(pred, target)); lambda fixed at 1
#                 before any run (the target is daily z-scored, so both terms have unit scale).
TRAIN_VARIANT = os.environ.get("E3S_TRAIN_VARIANT", "")
IC_LOSS_LAMBDA = 1.0
if TRAIN_VARIANT not in ("", "full_context", "label_jitter", "ic_loss", "data_order"):
    raise ValueError("unknown E3S_TRAIN_VARIANT: " + TRAIN_VARIANT)
NEW_PARAM_LR = float(os.environ.get("E3S_NEW_PARAM_LR", "1e-4"))  # framework-set; 1e-4 unless a preregistered grid says otherwise  # parameters added by edits (10x the parent rate; 2026-11-10, after pilot sx_p2)
LAST_NET = {}  # the parent network of the most recent make_model call (for harness-side diagnostics)
INIT_ATOL = 1e-6

ALLOWED_IMPORTS = {"torch", "torch.nn", "torch.nn.functional", "math"}
BANNED_NAMES = {"open", "eval", "exec", "compile", "getattr", "setattr", "delattr", "globals", "locals",
                "vars", "__import__", "breakpoint", "input", "memoryview", "help", "dir", "type", "object"}
ALLOWED_DUNDERS = {"__init__"}
BANNED_ATTRS = {"load", "save", "hub", "from_file", "utils", "classes", "ops", "library", "jit", "package",
                "f_globals", "f_locals", "f_back", "gi_frame", "tb_frame", "modules", "system", "popen",
                "register_forward_hook", "register_forward_pre_hook", "register_full_backward_hook",
                "register_backward_hook", "set_grad_enabled", "manual_seed", "seed", "set_rng_state",
                "get_rng_state", "set_default_dtype", "set_default_tensor_type"}


# ---- candidate source checks and runtime guard -------------------------------

def check_source(src):
    """Reject candidate source that steps outside the allowed language subset."""
    tree = ast.parse(src)
    problems = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            problems += ["import " + a.name for a in node.names if a.name not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            if node.module not in ALLOWED_IMPORTS or node.level:
                problems.append("from %s import" % node.module)
            problems += ["import _" for a in node.names if a.name.startswith("_")]
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append("name " + node.id)
        elif isinstance(node, ast.Attribute) and ((node.attr.startswith("_") and node.attr not in ALLOWED_DUNDERS)
                                                 or node.attr in BANNED_ATTRS):
            problems.append("attribute ." + node.attr)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append("global/nonlocal")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body):
        problems.append("no top-level build(base)")
    if problems:
        raise ValueError("candidate source rejected: " + "; ".join(sorted(set(problems))[:12]))


def install_guard(read_deny, write_allow):
    """Audit hook: no reads under read_deny, no writes outside write_allow, no processes or sockets."""
    deny = [os.path.realpath(p) for p in read_deny]
    allow = [os.path.realpath(p) for p in write_allow]
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_APPEND | os.O_TRUNC

    def under(path, roots):
        return any(path == r or path.startswith(r + os.sep) for r in roots)

    def hook(event, args):
        if event == "open":
            path, mode, flags = args
            if isinstance(path, int) or path is None:
                return
            p = os.path.realpath(os.fsdecode(path))
            writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or bool((flags or 0) & write_flags)
            if writing and not under(p, allow):
                raise PermissionError("E3-S guard: write outside work directory: " + p)
            if under(p, deny) and not under(p, allow):
                raise PermissionError("E3-S guard: read of protected path: " + p)
        elif event in ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork",
                       "socket.__new__", "socket.connect", "socket.bind", "ctypes.dlopen", "pty.spawn"):
            raise PermissionError("E3-S guard: %s is not allowed" % event)

    sys.addaudithook(hook)


def load_build(path, src=None):
    src = Path(path).read_text() if src is None else src
    check_source(src)
    module = types.ModuleType("candidate")
    exec(compile(src, str(path), "exec"), module.__dict__)
    if not callable(module.__dict__.get("build")):
        raise ValueError("candidate defines no callable build(base)")
    build = module.__dict__["build"]
    if build.__code__.co_argcount == 1:
        return lambda current, net: build(current)
    return build


class gpu_slot:
    """Hold one of n GPU slots shared by every scheduler process in the container (file locks)."""

    def __init__(self, n=None, root=Path.home() / ".gpu_slots"):
        self.n = int(n or os.environ.get("E3S_GPU_SLOTS", 6))
        self.root = Path(root)

    def __enter__(self):
        import fcntl
        self.root.mkdir(parents=True, exist_ok=True)
        while True:
            for k in range(self.n):
                f = open(self.root / ("slot_%d" % k), "w")
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.f = f
                    return k
                except OSError:
                    f.close()
            time.sleep(5)

    def __exit__(self, *exc):
        self.f.close()


# ---- numerics, data, and the parent recipe ------------------------------------

def paper_imports():
    for p in (PAPER, PAPER / "third_party/qlib"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import qlib  # noqa: F401  (TSDataSampler pickles)
    import torch
    return torch


def numerics(torch, threads):
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def seed_all(torch, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def recipe():
    return json.loads((STRUCT / "parent_recipe.json").read_text())


LEGACY_PROMOTION_BLOCKS = ("A_fit", "A_probe", "B_fit", "B_select")


def promotion_blocks():
    """Promotion-window sampler blocks of this data bundle (v1: A_fit..B_select; v2: PROM)."""
    return tuple(recipe().get("promotion_blocks", LEGACY_PROMOTION_BLOCKS))


def frozen_parents():
    """The bundle's frozen parent record (frozen_parents.json, shipped with the data), or None for v1 bundles."""
    path = STRUCT / "frozen_parents.json"
    return json.loads(path.read_text()) if path.exists() else None


def load_sampler(name, zero_label=False):
    with (STRUCT / (name + "_sampler.pkl")).open("rb") as stream:  # trusted project-generated sampler
        sampler = pickle.load(stream)
    if zero_label:
        sampler.data_arr = np.array(sampler.data_arr, copy=True)
        sampler.data_arr[:, -1] = 0.0
    return sampler


def daily_positions(index):
    values = index.get_level_values("datetime")
    cuts = np.flatnonzero(np.r_[True, values[1:] != values[:-1], True])
    return [(str(values[lo])[:10], np.arange(lo, hi)) for lo, hi in zip(cuts[:-1], cuts[1:])]


class Reference:
    """Scoring reference (same rows, mask, and daily IC as fixed_evaluator.FixedReference)."""

    def __init__(self, path):
        data = json.loads(Path(path).read_text())
        self.index = pd.MultiIndex.from_tuples([(pd.Timestamp(d), i) for d, i, _ in data["rows"]],
                                               names=["datetime", "instrument"])
        self.labels = np.array([np.nan if y is None else y for _, _, y in data["rows"]], dtype=np.float64)
        self.mask = np.isfinite(self.labels)
        self.groups = daily_positions(self.index)

    def score(self, index, pred, daily_out=None):
        if not index.equals(self.index):
            raise RuntimeError("prediction rows differ from the reference")
        pred = np.asarray(pred, dtype=np.float64)
        daily = []
        for day, positions in self.groups:
            positions = positions[self.mask[positions]]
            daily.append(float(np.corrcoef(pred[positions], self.labels[positions])[0, 1]))
        if daily_out is not None:
            daily_out[:] = daily
        return float(np.mean(daily))


def state_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        arr = value.detach().cpu().contiguous().numpy()
        digest.update((name + str(arr.dtype) + str(arr.shape)).encode())
        digest.update(arr.tobytes())
    return digest.hexdigest()


def prepare_training_batch(batch, torch, parent):
    """parent_runner.trim_training_batch / prepare_training_batch, trimmed_endpoints context."""
    x, y = batch[:, :, :-1], batch[:, -1, -1]
    if not torch.isfinite(x).all() or not torch.isfinite(y).all():
        raise RuntimeError("nonfinite learning endpoints/features")
    n = len(y)
    k = math.floor(parent["label_drop_fraction_per_tail"] * n)
    keep = torch.zeros(n, dtype=torch.bool, device=y.device)
    order = torch.sort(y).indices
    keep[order[k:n - k]] = True
    target = y[keep]
    target = (target - target.mean()) / (target.std(unbiased=True) + parent["label_zscore_epsilon"])
    if TRAIN_VARIANT == "full_context":
        return x, target, keep
    return x[keep], target


def jitter_labels(batch, torch, generator):
    """label_jitter null: add 1e-3 x (daily SD) Gaussian noise to the raw label column."""
    y = batch[:, -1, -1]
    noise = torch.randn(y.shape, generator=generator, dtype=torch.float32).to(y.device)
    batch = batch.clone()
    batch[:, -1, -1] = y + 1e-3 * y.std(unbiased=True) * noise
    return batch


def predict(model, sampler, torch, days=None):
    """Full-cross-section inference, one forward pass per day; returns (index, predictions)."""
    model.eval()
    chunks, selected = [], []
    with torch.inference_mode():
        for day, positions in daily_positions(sampler.get_index()):
            if days is not None and day not in days:
                continue
            x = torch.as_tensor(sampler[positions], device="cuda:0", dtype=torch.float32)[:, :, :-1]
            pred = model(x).reshape(-1)
            if pred.shape != (len(positions),) or not torch.isfinite(pred).all():
                raise RuntimeError("invalid prediction on " + day)
            chunks.append(pred.cpu().numpy().copy())
            selected.append(positions)
    return sampler.get_index()[np.concatenate(selected)], np.concatenate(chunks)


def load_probes(rec):
    """{block: (sampler, reference)} for the recipe's probe windows (v3 bundles); empty otherwise."""
    return {b: (load_sampler(b), Reference(STRUCT / (b + "_reference.json"))) for b in rec.get("probe_blocks", [])}


def score_probes(model, probes, torch, save_dir=None):
    """Daily IC of a model on each probe window: {block: {"ic": [...], "dates": [...]}}.  Probe windows never
    select a checkpoint; they are scored on the checkpoint that P_stop selected.  With save_dir, the predictions
    are also written to probe_pred.npz (<block>: predictions in the sampler's row order)."""
    out, saved = {}, {}
    for block, (sampler, ref) in probes.items():
        index, pred = predict(model, sampler, torch)
        saved[block] = pred
        daily = []
        ref.score(index, pred, daily)
        out[block] = {"ic": daily, "dates": [d for d, _ in ref.groups]}
    if save_dir is not None and saved:
        np.savez_compressed(Path(save_dir) / "probe_pred.npz", **saved)
    return out


def save_pstop_pred(workdir, index, pred):
    """Seed-0 P_stop predictions of a selected checkpoint, for the search-window diagnostics."""
    np.savez_compressed(Path(workdir) / "pstop_pred.npz", dates=np.array([str(d)[:10] for d in index.get_level_values(0)]),
                        instruments=np.array(index.get_level_values(1), dtype=str), pred=pred)


def masked_after(sampler, day):
    """Copy of the sampler with every data row dated after `day` set to zero (time forcing)."""
    dates = sampler.data_index.get_level_values("datetime")
    out = copy.copy(sampler)
    arr = np.array(sampler.data_arr, copy=True)
    arr[: len(dates)][np.asarray(dates > pd.Timestamp(day))] = 0.0
    out.data_arr = arr
    return out


# ---- building and training a candidate ------------------------------------------

def make_model(builds, seed, parent, probe_x, torch):
    """Parent network with the frozen parent's initialization, then each edit of the chain in order.

    builds: a build(current, net) or a list of them (a lineage's edits followed by the candidate).
    Every edit is checked against the system it applies to: it keeps all earlier parameters with
    their initial values, starts from the same function, and adds at most MAX_EXTRA_PARAMS."""
    from torch import nn
    from src.DownGate_static import DownGate_static
    builds = builds if isinstance(builds, (list, tuple)) else [builds]
    seed_all(torch, seed)
    net = DownGate_static(d_model=parent["d_model"], down_count=parent["down_count"], delay_lst=parent["delays"])
    base_ids = {id(p) for p in net.parameters()}
    current, extra = net, 0
    for k, build in enumerate(builds):
        snapshot = [(p, p.detach().clone()) for p in current.parameters()]
        model = build(current, net)
        if not isinstance(model, nn.Module):
            raise ValueError("build must return a torch.nn.Module")
        params = list(model.parameters())
        ids = {id(p) for p in params}
        if any(id(p) not in ids or not torch.equal(p.detach(), v) for p, v in snapshot):
            raise ValueError("check 1 failed (edit %d): an earlier parameter was removed, replaced, or "
                             "re-initialized" % k)
        added = sum(p.numel() for p in params if id(p) not in {id(q) for q, _ in snapshot})
        if added > MAX_EXTRA_PARAMS:
            raise ValueError("check 3 failed (edit %d): %d new parameters > %d" % (k, added, MAX_EXTRA_PARAMS))
        prev = current.to("cuda:0")
        model = model.to("cuda:0")
        model.eval(), prev.eval()
        with torch.no_grad():
            a, b = model(probe_x).reshape(-1), prev(probe_x).reshape(-1)
        if a.shape != b.shape or not torch.isfinite(a).all():
            raise ValueError("model output must be one finite score per stock")
        gap = float((a - b).abs().max())
        if gap > INIT_ATOL:
            raise ValueError("check 2 failed (edit %d): initial output differs from the system it edits by %.3g "
                             "(join new structure through zero-initialized paths)" % (k, gap))
        current = model
    LAST_NET["net"] = net
    extra = sum(p.numel() for p in current.parameters() if id(p) not in base_ids)
    return current, extra


def param_groups(model, net, lr):
    """CMR-Net's own parameters at the parent learning rate; parameters added by edits at NEW_PARAM_LR.
    Without added parameters this is the parent recipe exactly (one group)."""
    base = {id(p) for p in net.parameters()}
    old = [p for p in model.parameters() if id(p) in base]
    new = [p for p in model.parameters() if id(p) not in base]
    return [{"params": old, "lr": lr}] + ([{"params": new, "lr": NEW_PARAM_LR}] if new else [])


def fit_groups(p_fit, rec):
    """Training days of the P_fit sampler, without the ranges the recipe excludes (v3 probe windows with their
    purge and embargo days).  Without fit_exclude every day is kept, as in the parent recipe."""
    excluded = rec.get("fit_exclude", [])
    return [g for g in daily_positions(p_fit.get_index()) if not any(lo <= g[0] <= hi for lo, hi in excluded)]


def train(get_build, seed, workdir, torch, max_epochs=None):
    """Train one seed with the parent recipe; save the selected checkpoint; return a summary.

    get_build() is called once the data are in memory; it installs the guard and loads the candidate."""
    from base_model_qlib import clip_grad_value_complex_safe
    rec = recipe()
    parent = rec["parent"]
    numerics(torch, rec["cpu_threads"])
    workdir = Path(workdir)
    p_fit, p_stop = load_sampler("P_fit"), load_sampler("P_stop")
    ref = Reference(STRUCT / "P_stop_reference.json")
    probes = load_probes(rec)  # read before the guard; scored once, on the selected checkpoint
    probe_positions = daily_positions(p_stop.get_index())[0][1]
    probe_x = torch.as_tensor(p_stop[probe_positions], device="cuda:0", dtype=torch.float32)[:, :, :-1]
    model, extra = make_model(get_build(), seed, parent, probe_x, torch)
    optimizer = torch.optim.Adam(param_groups(model, LAST_NET["net"], parent["learning_rate"]), foreach=False)
    groups = fit_groups(p_fit, rec)
    jitter_gen = torch.Generator().manual_seed(10_000 + seed) if TRAIN_VARIANT == "label_jitter" else None
    order_rng = np.random.RandomState(20_000 + seed) if TRAIN_VARIANT == "data_order" else np.random
    started = time.monotonic()
    best, best_epoch, bad, history = -math.inf, -1, 0, []
    for epoch in range(max_epochs or parent["max_epochs"]):
        model.train()
        for g in order_rng.permutation(len(groups)):
            _, positions = groups[g]
            batch = torch.as_tensor(p_fit[positions], device="cuda:0", dtype=torch.float32)
            if jitter_gen is not None:
                batch = jitter_labels(batch, torch, jitter_gen)
            prepared = prepare_training_batch(batch, torch, parent)
            x, y = prepared[0], prepared[1]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x)
            if pred.shape != (len(x),) or not torch.isfinite(pred).all():
                raise RuntimeError("invalid training prediction")
            if len(prepared) == 3:  # full_context: only the kept stocks enter the loss
                pred = pred[prepared[2]]
            loss = torch.mean((pred - y) ** 2)
            if TRAIN_VARIANT == "ic_loss":
                pc, yc = pred - pred.mean(), y - y.mean()
                corr = (pc * yc).sum() / (torch.sqrt((pc * pc).sum() * (yc * yc).sum()) + 1e-12)
                loss = loss + IC_LOSS_LAMBDA * (1 - corr)
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss.backward()
            clip_grad_value_complex_safe(model.parameters(), parent["gradient_clip_value"])
            optimizer.step()
        index, pred = predict(model, p_stop, torch)
        daily = []
        score = ref.score(index, pred, daily)
        selected = epoch >= parent["first_checkpoint_epoch_index"] and score > best
        if selected:
            best, best_epoch, bad, best_daily = score, epoch, 0, daily
            torch.save(model.state_dict(), workdir / "selected.pt")
        elif epoch >= parent["first_checkpoint_epoch_index"]:
            bad += 1
        history.append({"epoch": epoch, "P_stop_IC": score, "selected": selected})
        print(json.dumps(history[-1]), flush=True)
        if bad >= parent["patience"]:
            break
    if best_epoch < 0:
        raise RuntimeError("no selectable checkpoint")
    model.load_state_dict(torch.load(workdir / "selected.pt", map_location="cuda:0", weights_only=True))
    index, pred = predict(model, p_stop, torch)
    save_pstop_pred(workdir, index, pred)
    return model, {"seed": seed, "selected_epoch": best_epoch, "P_stop_IC": best, "P_stop_daily_ic": best_daily,
                   "P_stop_dates": [d for d, _ in ref.groups], "epochs": history,
                   "probe_daily_ic": score_probes(model, probes, torch),
                   "extra_params": extra, "selected_state_sha256": state_hash(model),
                   "train_seconds": time.monotonic() - started, "train_variant": TRAIN_VARIANT, "new_param_lr": NEW_PARAM_LR}
