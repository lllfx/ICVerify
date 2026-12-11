"""One E3-S job: train a structural candidate for one seed, or run its inference.

    struct_job.py train --cand c.py --seed 0 --out DIR
    struct_job.py infer --cand c.py --seed 0 --out DIR --tf-days tf_days.json   (evaluator only)
    struct_job.py pstop --cand c.py --seed 0 --out DIR       (search-window daily IC of a trained job)

Data are loaded before the candidate's code runs; the candidate then runs under
an audit hook that blocks reads of the data directories, writes outside the job
directory, subprocesses, and sockets.  Inference loads the A+B samplers with the
label channel set to zero and loads no labels; scoring happens elsewhere.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import struct_lib as S

HOME = Path("/home/agent")
TF_ABS, TF_REL = 1e-9, 1e-6


def guarded_loader(cand, out, chain=()):
    # Sources are read before the guard, which blocks the job tree's parents.
    srcs = [(p, Path(p).read_text()) for p in list(chain) + [cand]]

    def get_build():
        S.install_guard(read_deny=[HOME / "data", HOME / "eval", HOME / "runs", HOME / "tf_providers"],
                        write_allow=[out, "/tmp", "/dev/shm", HOME / ".cache", HOME / ".nv"])
        return [S.load_build(p, src) for p, src in srcs]
    return get_build


def run_train(args, torch):
    model, summary = S.train(guarded_loader(args.cand, args.out, args.chain), args.seed, args.out, torch, args.max_epochs)
    return summary


def run_infer(args, torch):
    rec = S.recipe()
    S.numerics(torch, rec["cpu_threads"])
    blocks = {b: S.load_sampler(b, zero_label=True) for b in S.promotion_blocks()}
    tf_days = json.loads(Path(args.tf_days).read_text())
    state = torch.load(Path(args.out) / "selected.pt", map_location="cpu", weights_only=True)
    first = blocks[S.promotion_blocks()[0]]
    probe_positions = S.daily_positions(first.get_index())[0][1]
    probe_x = torch.as_tensor(first[probe_positions], device="cuda:0", dtype=torch.float32)[:, :, :-1]
    model, _ = S.make_model(guarded_loader(args.cand, args.out, args.chain)(), args.seed, rec["parent"], probe_x, torch)
    model.load_state_dict({k: v.to("cuda:0") for k, v in state.items()})
    preds, mism, rows = {}, 0, 0
    for b, sampler in blocks.items():
        index, pred = S.predict(model, sampler, torch)
        if not index.equals(sampler.get_index()):
            raise RuntimeError("prediction rows differ from the sampler index: " + b)
        preds[b] = pred
        days = [d for d, _ in S.daily_positions(index)]
        for t in [d for d in tf_days if d in set(days)]:
            full_pos = S.daily_positions(index)[days.index(t)][1]
            _, tp = S.predict(model, S.masked_after(sampler, t), torch, days={t})
            bad = ~np.isclose(pred[full_pos], tp, rtol=TF_REL, atol=TF_ABS)
            mism += int(bad.sum())
            rows += len(tp)
    np.savez_compressed(Path(args.out) / "ab_pred.npz", **preds)
    return {"seed": args.seed, "tf_mismatch": mism, "tf_rows": rows, "state_sha256": S.state_hash(model)}


def run_pstop(args, torch):
    """Recompute the selected checkpoint's daily P_stop IC (head baseline and replay check)."""
    rec = S.recipe()
    S.numerics(torch, rec["cpu_threads"])
    p_stop = S.load_sampler("P_stop")
    ref = S.Reference(S.STRUCT / "P_stop_reference.json")
    state = torch.load(Path(args.out) / "selected.pt", map_location="cpu", weights_only=True)
    probe_positions = S.daily_positions(p_stop.get_index())[0][1]
    probe_x = torch.as_tensor(p_stop[probe_positions], device="cuda:0", dtype=torch.float32)[:, :, :-1]
    model, _ = S.make_model(guarded_loader(args.cand, args.out, args.chain)(), args.seed, rec["parent"], probe_x, torch)
    model.load_state_dict({k: v.to("cuda:0") for k, v in state.items()})
    index, pred = S.predict(model, p_stop, torch)
    S.save_pstop_pred(args.out, index, pred)
    daily = []
    score = ref.score(index, pred, daily)
    return {"seed": args.seed, "P_stop_IC": score, "P_stop_daily_ic": daily, "P_stop_dates": [d for d, _ in ref.groups],
            "selected_state_sha256": S.state_hash(model)}


def run_probes(args, torch):
    """Probe-window daily IC of a trained checkpoint (selected.pt in --out)."""
    rec = S.recipe()
    S.numerics(torch, rec["cpu_threads"])
    p_stop = S.load_sampler("P_stop")
    probes = S.load_probes(rec)
    state = torch.load(Path(args.out) / "selected.pt", map_location="cpu", weights_only=True)
    probe_x = torch.as_tensor(p_stop[S.daily_positions(p_stop.get_index())[0][1]], device="cuda:0", dtype=torch.float32)[:, :, :-1]
    model, _ = S.make_model(guarded_loader(args.cand, args.out, args.chain)(), args.seed, rec["parent"], probe_x, torch)
    model.load_state_dict({k: v.to("cuda:0") for k, v in state.items()})
    return {"seed": args.seed, "probe_daily_ic": S.score_probes(model, probes, torch, save_dir=args.out),
            "state_sha256": S.state_hash(model)}


def run_branches(args, torch):
    """Per-branch outputs of the parent network (inputs of its down_mix fusion) on P_stop."""
    import numpy as np
    rec = S.recipe()
    S.numerics(torch, rec["cpu_threads"])
    p_stop = S.load_sampler("P_stop")
    ref = S.Reference(S.STRUCT / "P_stop_reference.json")
    state = torch.load(Path(args.out) / "selected.pt", map_location="cpu", weights_only=True)
    probe_positions = S.daily_positions(p_stop.get_index())[0][1]
    probe_x = torch.as_tensor(p_stop[probe_positions], device="cuda:0", dtype=torch.float32)[:, :, :-1]
    model, _ = S.make_model(guarded_loader(args.cand, args.out, args.chain)(), args.seed, rec["parent"], probe_x, torch)
    model.load_state_dict({k: v.to("cuda:0") for k, v in state.items()})
    net = S.LAST_NET["net"]
    captured = []
    handle = net.down_mix.register_forward_pre_hook(lambda mod, inp: captured.append(inp[0].detach().cpu().numpy()))
    index, pred = S.predict(model, p_stop, torch)
    handle.remove()
    branches = np.concatenate(captured)
    names = ["down_%d" % i for i in range(net.down_count + 1)] + ["gate_delay_%d" % d for d in net.delay_lst]
    daily = {n: [] for n in names}
    for day, pos in ref.groups:
        pos = pos[ref.mask[pos]]
        for j, n in enumerate(names):
            daily[n].append(float(np.corrcoef(branches[pos, j], ref.labels[pos])[0, 1]))
    w = net.down_mix.weight.detach().cpu().numpy().ravel().tolist()
    return {"branches": names, "down_mix_weight": w, "down_mix_bias": float(net.down_mix.bias.detach().cpu()),
            "mean_ic": {n: float(np.mean(v)) for n, v in daily.items()},
            "t": {n: float(np.mean(v) / (np.std(v, ddof=1) / np.sqrt(len(v)))) for n, v in daily.items()},
            "corr": np.corrcoef(branches.T).round(3).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("train", "infer", "pstop", "branches", "probes"))
    ap.add_argument("--cand", type=Path, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tf-days", type=Path)
    ap.add_argument("--max-epochs", type=int, help="development smoke tests only")
    ap.add_argument("--chain", type=Path, help="JSON list of edit files applied before the candidate")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    args.cand, args.out = args.cand.resolve(), args.out.resolve()
    args.chain = [str(Path(p).resolve()) for p in json.loads(args.chain.read_text())] if args.chain else []
    result_path = args.out / ("%s_result.json" % args.mode)
    torch = S.paper_imports()
    try:
        run = {"train": run_train, "infer": run_infer, "pstop": run_pstop, "branches": run_branches, "probes": run_probes}[args.mode]
        result = {"status": "ok", **run(args, torch)}
    except Exception as exc:
        result = {"status": "error", "error": ("".join(traceback.format_exception_only(type(exc), exc)))[-1500:]}
    # The guard forbids writes outside the job directory, which holds result_path.
    result_path.write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({k: v for k, v in result.items() if k != "epochs"}, default=float))
    sys.exit(0 if result["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
