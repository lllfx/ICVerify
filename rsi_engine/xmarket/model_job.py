"""Cross-market study: train one model on one (universe, origin) cell with one seed (XMARKET_PREREG_v1, section 3).

A thin entry over rsi_engine/aprime/model_job.py, which is imported unchanged: gru, master and cmrnet call the pilot's
functions on this cell's bundle (rsi_engine/xmarket/origins.bundle_dir), so a CSI300 run on Y2022-Y2024 is the pilot's
run on T1-T3.  The LightGBM reference is trained here with a selectable label rule (lgbm_rule.py):
  lgbm        official Qlib rule (DropnaLabel + per-day z-score), official Alpha158 parameters, early stopping on
              validation l2 after 50 rounds, at most 1000 rounds; the reference of the confirmatory study (D3)
  lgbm_pilot  the pilot's trimmed-label rule; sensitivity only
  lgbm_lr005  the official rule with learning rate 0.05 instead of 0.2, at most 4000 rounds, early stopping after 200
              (rounds and patience scaled by the same factor of four); sensitivity only (D8)
Everything else (features of day t, validation target, prediction, state hash) is the pilot's run_lgbm.
TimeMixer, iTransformer, DUET and LIFT (src/, the classes of the AAAI submission, hyperparameters fixed in the source)
are trained with the frozen parent recipe exactly as the pilot trains MASTER: struct_lib.make_model seeds and builds
the network, one batch per trading day, trimmed and z-scored training labels, Adam, gradient clipping, at most 20
epochs.  The checkpoint is the recipe's rule (best P_stop IC from epoch index 2 on, patience 5) and training stops
when that rule stops.  The learning rate is the model's entry in configs/paper_final_hyperparameters.yaml.
DUET is trained with its load-balancing loss (D4): the expert-routing layer of the model returns
cv^2(importance) + cv^2(load) with coefficient 1 (layers/linear_extractor_cluster.py), which src/duet.py discards; a
forward hook on that layer collects it and it is added to the daily MSE.  src/duet.py is not modified.
Inference of these four is seeded: DUET samples a channel mask in every forward pass, also in eval mode
(layers/masked_attention.py), so after training the random generators are reset to a fixed function of (seed, block)
before each block is predicted, and to one fixed value before every prediction of the time-forcing check.  A block's
predictions then do not depend on which blocks were predicted before it, and the check compares the full and the
masked input under the same random draws.  Training and the selected state are not touched by this.
Outputs in --out: pred_<rule>.npz, result.json (daily IC per block, selection, state hashes, time forcing, seconds).
Only the selection window is printed; evaluation-year scores are read by the frozen analysis alone.
Usage: python -m rsi_engine.xmarket.model_job --model lgbm --universe csi800 --origin Y2016 --seed 0 --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import types
import zlib

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from rsi_engine.xmarket import origins as O

PAPER_MODELS = {"timemixer": ("TimeMixer", "src/TimeMixer.py"), "itransformer": ("iTransformer", "src/iTransformer.py"),
                "duet": ("DUET", "src/duet.py"), "lift": ("LIFT", "src/LIFT.py")}  # --model: (class and yaml name, file)
HYPER = ROOT / "configs/paper_final_hyperparameters.yaml"
MODELS = ("lgbm", "lgbm_pilot", "lgbm_lr005", "gru", "master", "cmrnet") + tuple(PAPER_MODELS)
LGBM_ARMS = {"lgbm": ("official", {}), "lgbm_pilot": ("pilot", {}),
             "lgbm_lr005": ("official", {"learning_rate": 0.05, "rounds": 4000, "patience": 200})}


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--universe", choices=O.UNIVERSES, required=True)
    ap.add_argument("--origin", choices=tuple(O.ORIGINS), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-epochs", type=int, help="smoke tests only")
    return ap.parse_args()


ARGS = parse() if __name__ == "__main__" else None
if ARGS is not None:
    bundle = O.bundle_dir(ARGS.universe, ARGS.origin)
    if not (bundle / "build_manifest.json").exists():
        raise SystemExit("data bundle missing, build it first: %s" % bundle)
    os.environ["E3S_DATA"] = str(bundle)  # must be set before struct_lib is imported
    os.environ.setdefault("E3S_PAPER", "/data/rsi_export/e3_struct/paper")
import numpy as np
from rsi_engine.aprime import model_job as J  # unchanged pilot code; imports struct_lib on this cell's bundle
from rsi_engine.xmarket import lgbm_rule

S = J.S


def run_lgbm(args, torch, rule, learning_rate=None, rounds=1000, patience=50):
    import lightgbm as lgb
    import yaml
    kw = dict(yaml.safe_load(J.LGB_CONFIG.read_text())["task"]["model"]["kwargs"])
    params = {"objective": kw.pop("loss"), "verbosity": -1, **kw, "seed": args.seed, "deterministic": True,
              "force_row_wise": True}
    if learning_rate is not None:
        params["learning_rate"] = learning_rate
    x, y, groups = J.flat(S.load_sampler("P_fit"))
    keep, target = lgbm_rule.fit_targets(y, groups, rule)
    xv, yv, gv = J.flat(S.load_sampler("P_stop"))
    vkeep, vtarget = lgbm_rule.valid_targets(yv, gv)
    train = lgb.Dataset(x[keep], label=target[keep])
    valid = lgb.Dataset(xv[vkeep], label=vtarget[vkeep], reference=train)
    hist = {}
    model = lgb.train(params, train, num_boost_round=rounds, valid_sets=[valid], valid_names=["valid"],
                      callbacks=[lgb.early_stopping(patience, verbose=False), lgb.record_evaluation(hist)])
    preds = {}
    for b in J.blocks():
        s = S.load_sampler(b, zero_label=True)
        xb, _, _ = J.flat(s)
        preds[b] = (s.get_index(), model.predict(xb, num_iteration=model.best_iteration))
    text = model.model_to_string(num_iteration=model.best_iteration)

    def predict_day(sampler, t):
        pos = dict(S.daily_positions(sampler.get_index()))[t]
        return model.predict(np.asarray(sampler[pos])[:, -1, :158], num_iteration=model.best_iteration)
    sel = {"best_iteration": model.best_iteration, "valid_l2": hist["valid"]["l2"], "params": params,
           "label_rule": rule, "max_rounds": rounds, "early_stopping_rounds": patience, "fit_rows": int(keep.sum()),
           "state_sha256": hashlib.sha256(text.encode()).hexdigest()}
    return {"main": preds}, {"main": sel}, predict_day


def install_paper_model(name, torch):
    """Make struct_lib.make_model build src/<name> (as master_job.install_master does for MASTER); returns its record.

    The class is wrapped so that it returns one score per stock, shape (stocks,), whatever trailing axes it keeps."""
    cls_name, rel = PAPER_MODELS[name]
    S.paper_imports()  # the paper tree first on sys.path: base_model, layers
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    spec = importlib.util.spec_from_file_location("xmarket_src_" + name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = getattr(mod, cls_name)

    class PerStock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = cls()

        def forward(self, x):
            return self.net(x).reshape(-1)

    shim = types.ModuleType("src.DownGate_static")
    shim.DownGate_static = lambda d_model, down_count, delay_lst: PerStock()
    sys.modules["src.DownGate_static"] = shim
    import yaml
    lr = float(yaml.safe_load(HYPER.read_text())["models"][cls_name]["learning_rate"])
    layers = sorted({m.__file__ for k, m in sys.modules.items()
                     if (k == "layers" or k.startswith("layers.") or k == "base_model") and getattr(m, "__file__", None)})
    return {"class": cls_name, "learning_rate": lr,
            "source_sha256": hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(),
            "hyperparameter_file_sha256": hashlib.sha256(HYPER.read_bytes()).hexdigest(),
            "imported_sha256": {f: hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in layers}}


def run_paper(args, torch, name):
    from base_model_qlib import clip_grad_value_complex_safe
    record = install_paper_model(name, torch)
    rec = S.recipe()
    parent = rec["parent"]
    S.numerics(torch, rec["cpu_threads"])
    p_fit, p_stop = S.load_sampler("P_fit"), S.load_sampler("P_stop")
    ref = S.Reference(S.STRUCT / "P_stop_reference.json")
    probe_x = torch.as_tensor(p_stop[S.daily_positions(p_stop.get_index())[0][1]], device="cuda:0", dtype=torch.float32)[:, :, :-1]
    model, _ = S.make_model([lambda c, n: c], args.seed, parent, probe_x, torch)  # same RNG path as struct_lib.train
    aux = None
    if name == "duet":  # D4: the load-balancing loss of the expert routing, which src/duet.py's forward drops
        aux = {}
        S.LAST_NET["net"].net.cluster.register_forward_hook(lambda module, inputs, output: aux.__setitem__("loss", output[1]))
    opt = torch.optim.Adam(S.param_groups(model, S.LAST_NET["net"], record["learning_rate"]), foreach=False)
    groups = S.fit_groups(p_fit, rec)
    log, best, best_epoch, best_state, bad = [], -np.inf, -1, None, 0
    started = time.monotonic()
    for epoch in range(args.max_epochs or 20):
        model.train()
        losses, balance = [], []
        for g in np.random.permutation(len(groups)):
            batch = torch.as_tensor(p_fit[groups[g][1]], device="cuda:0", dtype=torch.float32)
            x, y = S.prepare_training_batch(batch, torch, parent)[:2]
            opt.zero_grad(set_to_none=True)
            if aux is not None:
                aux.pop("loss", None)
            pred = model(x)
            if pred.shape != y.shape:
                raise RuntimeError("model output %s does not match the targets %s" % (tuple(pred.shape), tuple(y.shape)))
            loss = mse = torch.mean((pred - y) ** 2)
            if aux is not None:
                extra = aux["loss"].sum()  # KeyError if the routing layer did not run: the hook is not in place
                if not torch.isfinite(extra) or extra.requires_grad is False:
                    raise RuntimeError("load-balancing loss is not a finite differentiable value")
                loss = mse + extra
                balance.append(float(extra.detach()))
            loss.backward()
            clip_grad_value_complex_safe(model.parameters(), parent["gradient_clip_value"])
            opt.step()
            losses.append(float(mse.detach()))
        index, pred = S.predict(model, p_stop, torch)
        ic = ref.score(index, pred)
        log.append({"epoch": epoch, "train_mse": float(np.mean(losses)), "P_stop_IC": ic,
                    **({"load_balancing_loss": float(np.mean(balance))} if aux is not None else {})})
        print(json.dumps(log[-1]), flush=True)
        if epoch < parent["first_checkpoint_epoch_index"]:
            continue
        if ic > best:  # the recipe rule of struct_lib.train, applied while training
            best, best_epoch, bad = ic, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= parent["patience"]:
                break
    if best_state is None:  # fewer epochs than the first eligible one (smoke tests only)
        best_epoch, best_state = log[-1]["epoch"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    seconds = time.monotonic() - started
    model.load_state_dict({k: v.to("cuda:0") for k, v in best_state.items()})

    def reseed(tag):  # inference only, after training: fixed random draws for one block or one check
        value = zlib.crc32(("%s/%d/%s" % (name, args.seed, tag)).encode())
        torch.manual_seed(value)
        torch.cuda.manual_seed_all(value)
        return value

    def predict_day(sampler, t):
        pos = dict(S.daily_positions(sampler.get_index()))[t]
        reseed("time_forcing")
        model.eval()
        with torch.inference_mode():
            return model(torch.as_tensor(sampler[pos], device="cuda:0", dtype=torch.float32)[:, :, :-1]).reshape(-1).cpu().numpy()
    preds, seeds = {}, {}
    for b in J.blocks():
        seeds[b] = reseed(b)
        preds[b] = S.predict(model, S.load_sampler(b, zero_label=True), torch)
    sel = {"selected_epoch": best_epoch, "epochs": log, "train_seconds": seconds, "state_sha256": S.state_hash(model),
           "parameters": int(sum(p.numel() for p in model.parameters())), "inference_seeds": seeds,
           "load_balancing_loss": aux is not None, **record}
    return {"main": preds}, {"main": sel}, predict_day


RUNNERS = {**{name: (lambda a, t, rule=rule, kw=kw: run_lgbm(a, t, rule, **kw)) for name, (rule, kw) in LGBM_ARMS.items()},
           "gru": J.run_gru, "master": J.run_master, "cmrnet": J.run_cmrnet,
           **{name: (lambda a, t, name=name: run_paper(a, t, name)) for name in PAPER_MODELS}}


def main():
    args = ARGS
    if os.environ.get("XARCH_FIT_CACHE") == "1":  # shared P_fit batches (rsi_engine/xarch/fit_cache.py); same values
        import fit_cache
        fit_cache.install()
    args.out.mkdir(parents=True, exist_ok=False)
    torch = S.paper_imports()
    if not args.model.startswith("lgbm"):
        S.numerics(torch, S.recipe()["cpu_threads"])
    started = time.monotonic()
    preds, sel, predict_day = RUNNERS[args.model](args, torch)
    result = {"model": args.model, "universe": args.universe, "origin": args.origin, "seed": args.seed,
              "bundle": str(S.STRUCT),
              "bundle_manifest_sha256": hashlib.sha256((S.STRUCT / "build_manifest.json").read_bytes()).hexdigest(),
              "code_sha256": {Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
                              for f in (__file__, J.__file__, O.__file__, lgbm_rule.__file__)}, "rules": {}}
    for rule, p in preds.items():
        np.savez_compressed(args.out / ("pred_%s.npz" % rule), **{b: v[1] for b, v in p.items()})
        result["rules"][rule] = {"selection": sel[rule], "scores": J.score_all(p)}
    if predict_day is not None:
        result["rules"]["main"]["time_forcing"] = J.time_forcing(predict_day, args.seed)
    result["seconds"] = time.monotonic() - started
    (args.out / "result.json").write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({r: {"P_stop_IC": v["scores"]["P_stop"]["mean_ic"],
                          "epoch": v["selection"].get("selected_epoch", v["selection"].get("best_iteration"))}
                      for r, v in result["rules"].items()}), flush=True)


if __name__ == "__main__":
    main()
