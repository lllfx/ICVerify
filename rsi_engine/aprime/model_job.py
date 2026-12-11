"""A' pilot: train one model on one origin with one seed and write its predictions (PILOT_PREREG_v1, section 3).

Models (all read the same origin bundle, /data/rsi_export/aprime/<origin>, through struct_lib with E3S_DATA set):
  lgbm    LightGBM on the 158 Alpha158 factors of day t (the last row of the 20-day window), official Qlib Alpha158
          parameters, training label trimmed 2.5% per tail and z-scored per day, validation label z-scored per day,
          early stopping on validation l2 after 50 rounds, at most 1000 rounds; deterministic, row-wise
  gru     Qlib's GRU (2 x 64, last step) on 158 factors x 20 days; label CSRankNorm per day; Adam 2e-4, batch 800
          random (stock, day) rows with drop_last, gradient value clip 3.0, at most 200 epochs, early stop on
          validation MSE with patience 10 (as qlib.contrib.model.pytorch_gru_ts; the per-epoch re-evaluation of the
          training loader, which only logs, is omitted)
  master  MASTER (author settings) trained for 20 epochs with the frozen v3 parent recipe; every epoch's training
          loss, search-window IC and state are kept, and two checkpoints are selected from the one trajectory:
          "orig" (author rule: first epoch with mean training MSE <= 0.95, else the last) and "ic" (the recipe rule:
          best validation IC from epoch index 2, patience 5)
  cmrnet  CMR-Net with the frozen v3 parent recipe (struct_lib.train)
Outputs in --out: pred_<rule>.npz (P_stop, TEST[, EXT] in sampler row order), result.json (daily IC per block,
selection, epoch log, state hashes, time forcing on sampled TEST days, seconds).  Trusted code only; no sealed data.
With XARCH_FIT_CACHE=1 and XARCH_FIT_CACHE_DIR=/dev/shm/aprime_<origin>, P_fit batches come from the shared cache.
Usage: python -m rsi_engine.aprime.model_job --model gru --origin T1 --seed 0 --out DIR
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
BUNDLES = Path("/data/rsi_export/aprime")
LGB_CONFIG = Path("/hyz/hyz/StockResearch/qlib/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml")
TF_DAYS = 5  # sampled TEST days for time forcing


def parse():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=("lgbm", "gru", "master", "cmrnet"), required=True)
    ap.add_argument("--origin", choices=("T1", "T2", "T3"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-epochs", type=int, help="smoke tests only")
    return ap.parse_args()


ARGS = parse() if __name__ == "__main__" else None
if ARGS is not None:
    os.environ["E3S_DATA"] = str(BUNDLES / ARGS.origin)
    os.environ.setdefault("E3S_PAPER", "/data/rsi_export/e3_struct/paper")
for p in (ROOT / "rsi_engine/e3", ROOT / "rsi_engine/xarch", ROOT):
    sys.path.insert(0, str(p))
import numpy as np
import struct_lib as S

BLOCKS = ("P_stop", "TEST", "EXT")


def blocks():
    return [b for b in BLOCKS if (S.STRUCT / (b + "_sampler.pkl")).exists()]


def score_all(preds):
    """{block: {"daily_ic": [...], "dates": [...], "mean_ic": x}} with the bundle's fixed references."""
    out = {}
    for b, (index, pred) in preds.items():
        ref = S.Reference(S.STRUCT / (b + "_reference.json"))
        daily = []
        mean = ref.score(index, pred, daily)
        out[b] = {"mean_ic": mean, "daily_ic": daily, "dates": [d for d, _ in ref.groups]}
    return out


def tf_days(seed):
    days = [d for d, _ in S.daily_positions(S.load_sampler("TEST").get_index())]
    rng = np.random.default_rng(1000 + seed)
    return sorted(rng.choice(days, size=TF_DAYS, replace=False).tolist())


def time_forcing(predict_day, seed):
    """Predictions for day t must not change when every row dated after t is zeroed (struct_lib.masked_after)."""
    sampler = S.load_sampler("TEST", zero_label=True)
    groups = dict(S.daily_positions(sampler.get_index()))
    worst, rows = 0.0, 0
    for t in tf_days(seed):
        full = predict_day(sampler, t)
        masked = predict_day(S.masked_after(sampler, t), t)
        worst = max(worst, float(np.max(np.abs(full - masked))))
        rows += len(groups[t])
    return {"days": tf_days(seed), "rows": rows, "max_abs_change": worst, "passed": worst <= 1e-6}


# ---- LightGBM -----------------------------------------------------------------------------------

def zscore(v):
    return (v - v.mean()) / (v.std(ddof=1) + 1e-8)


def flat(sampler):
    """(features of day t, raw labels, per-day positions) from a sampler's last window row."""
    groups = S.daily_positions(sampler.get_index())
    x = np.empty((len(sampler.get_index()), 158), dtype=np.float32)
    y = np.empty(len(sampler.get_index()), dtype=np.float64)
    for _, pos in groups:
        batch = np.asarray(sampler[pos])
        x[pos], y[pos] = batch[:, -1, :158], batch[:, -1, -1]
    return x, y, groups


def run_lgbm(args, torch):
    import lightgbm as lgb
    import yaml
    kw = dict(yaml.safe_load(LGB_CONFIG.read_text())["task"]["model"]["kwargs"])
    params = {"objective": kw.pop("loss"), "verbosity": -1, **kw, "seed": args.seed, "deterministic": True,
              "force_row_wise": True}
    x, y, groups = flat(S.load_sampler("P_fit"))
    keep, target = np.zeros(len(y), bool), np.zeros(len(y))
    for _, pos in groups:
        k = int(0.025 * len(pos))
        sel = pos[np.argsort(y[pos], kind="stable")[k:len(pos) - k]]
        keep[sel], target[sel] = True, zscore(y[sel])
    xv, yv, gv = flat(S.load_sampler("P_stop"))
    vkeep, vtarget = np.zeros(len(yv), bool), np.zeros(len(yv))
    for _, pos in gv:
        sel = pos[np.isfinite(yv[pos])]
        vkeep[sel], vtarget[sel] = True, zscore(yv[sel])
    train = lgb.Dataset(x[keep], label=target[keep])
    valid = lgb.Dataset(xv[vkeep], label=vtarget[vkeep], reference=train)
    hist = {}
    model = lgb.train(params, train, num_boost_round=1000, valid_sets=[valid], valid_names=["valid"],
                      callbacks=[lgb.early_stopping(50, verbose=False), lgb.record_evaluation(hist)])
    preds = {}
    for b in blocks():
        s = S.load_sampler(b, zero_label=True)
        xb, _, _ = flat(s)
        preds[b] = (s.get_index(), model.predict(xb, num_iteration=model.best_iteration))
    text = model.model_to_string(num_iteration=model.best_iteration)

    def predict_day(sampler, t):
        pos = dict(S.daily_positions(sampler.get_index()))[t]
        return model.predict(np.asarray(sampler[pos])[:, -1, :158], num_iteration=model.best_iteration)
    sel = {"best_iteration": model.best_iteration, "valid_l2": hist["valid"]["l2"], "params": params,
           "state_sha256": hashlib.sha256(text.encode()).hexdigest()}
    return {"main": preds}, {"main": sel}, predict_day


# ---- GRU --------------------------------------------------------------------------------------

def cs_rank(y, groups):
    """Qlib CSRankNorm on finite labels: per-day percentile rank (average ties) - 0.5, times 3.46."""
    import pandas as pd
    out = np.full(len(y), np.nan)
    for _, pos in groups:
        v = y[pos]
        f = np.isfinite(v)
        out[pos[f]] = (pd.Series(v[f]).rank(pct=True).to_numpy() - 0.5) * 3.46
    return out


def run_gru(args, torch):
    from torch import nn

    class GRUModel(nn.Module):  # qlib.contrib.model.pytorch_gru_ts.GRUModel
        def __init__(self, d_feat=158, hidden_size=64, num_layers=2, dropout=0.0):
            super().__init__()
            self.rnn = nn.GRU(input_size=d_feat, hidden_size=hidden_size, num_layers=num_layers, batch_first=True,
                              dropout=dropout)
            self.fc_out = nn.Linear(hidden_size, 1)

        def forward(self, x):
            out, _ = self.rnn(x)
            return self.fc_out(out[:, -1, :]).squeeze(-1)

    rec = S.recipe()
    S.numerics(torch, rec["cpu_threads"])
    p_fit, p_stop = S.load_sampler("P_fit"), S.load_sampler("P_stop")
    y = cs_rank(_labels(p_fit), S.daily_positions(p_fit.get_index()))
    yv = cs_rank(_labels(p_stop), S.daily_positions(p_stop.get_index()))
    vpos = np.flatnonzero(np.isfinite(yv))
    S.seed_all(torch, args.seed)
    model = GRUModel().to("cuda:0")
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    gen = torch.Generator().manual_seed(args.seed)
    n, bs = len(y), 800
    best, best_state, best_epoch, stop, log = -np.inf, None, -1, 0, []
    started = time.monotonic()
    for epoch in range(args.max_epochs or 200):
        model.train()
        perm = torch.randperm(n, generator=gen).numpy()
        for i in range(0, n - bs + 1, bs):  # drop_last
            idx = perm[i:i + bs]
            xb = torch.as_tensor(np.asarray(p_fit[idx])[:, :, :158], device="cuda:0", dtype=torch.float32)
            yb = torch.as_tensor(y[idx], device="cuda:0", dtype=torch.float32)
            pred = model(xb)
            loss = torch.mean((pred - yb) ** 2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), 3.0)
            opt.step()
        model.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, len(vpos) - bs + 1, bs):  # Qlib's valid loader also drops the last batch
                idx = vpos[i:i + bs]
                xb = torch.as_tensor(np.asarray(p_stop[idx])[:, :, :158], device="cuda:0", dtype=torch.float32)
                losses.append(float(torch.mean((model(xb) - torch.as_tensor(yv[idx], device="cuda:0", dtype=torch.float32)) ** 2)))
        score = -float(np.mean(losses))
        log.append({"epoch": epoch, "valid_loss": -score})
        print(json.dumps(log[-1]), flush=True)
        if score > best:
            best, best_epoch, stop = score, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            stop += 1
            if stop >= 10:
                break
    model.load_state_dict(best_state)

    def predict_day(sampler, t):
        pos = dict(S.daily_positions(sampler.get_index()))[t]
        with torch.no_grad():
            return model(torch.as_tensor(np.asarray(sampler[pos])[:, :, :158], device="cuda:0", dtype=torch.float32)).cpu().numpy()
    preds = {b: _predict_rows(S.load_sampler(b, zero_label=True), predict_day) for b in blocks()}
    sel = {"selected_epoch": best_epoch, "epochs": log, "train_seconds": time.monotonic() - started,
           "state_sha256": S.state_hash(model)}
    return {"main": preds}, {"main": sel}, predict_day


def _labels(sampler):
    y = np.empty(len(sampler.get_index()))
    for _, pos in S.daily_positions(sampler.get_index()):
        y[pos] = np.asarray(sampler[pos])[:, -1, -1]
    return y


def _predict_rows(sampler, predict_day):
    index = sampler.get_index()
    pred = np.empty(len(index))
    for d, pos in S.daily_positions(index):
        pred[pos] = predict_day(sampler, d)
    return index, pred


# ---- MASTER (one trajectory, two selection rules) and CMR-Net ----------------------------------------

def run_master(args, torch):
    import master_job
    from base_model_qlib import clip_grad_value_complex_safe
    master_job.install_master()
    rec = S.recipe()
    parent = rec["parent"]
    S.numerics(torch, rec["cpu_threads"])
    p_fit, p_stop = S.load_sampler("P_fit"), S.load_sampler("P_stop")
    ref = S.Reference(S.STRUCT / "P_stop_reference.json")
    probe_x = torch.as_tensor(p_stop[S.daily_positions(p_stop.get_index())[0][1]], device="cuda:0", dtype=torch.float32)[:, :, :-1]
    model, _ = S.make_model([lambda c, n: c], args.seed, parent, probe_x, torch)  # same RNG path as struct_lib.train
    opt = torch.optim.Adam(S.param_groups(model, S.LAST_NET["net"], parent["learning_rate"]), foreach=False)
    groups = S.fit_groups(p_fit, rec)
    log, states = [], []
    started = time.monotonic()
    for epoch in range(args.max_epochs or 20):
        model.train()
        losses = []
        for g in np.random.permutation(len(groups)):
            batch = torch.as_tensor(p_fit[groups[g][1]], device="cuda:0", dtype=torch.float32)
            x, y = S.prepare_training_batch(batch, torch, parent)[:2]
            opt.zero_grad(set_to_none=True)
            loss = torch.mean((model(x) - y) ** 2)
            loss.backward()
            clip_grad_value_complex_safe(model.parameters(), parent["gradient_clip_value"])
            opt.step()
            losses.append(float(loss.detach()))
        index, pred = S.predict(model, p_stop, torch)
        ic = ref.score(index, pred)
        log.append({"epoch": epoch, "train_mse": float(np.mean(losses)), "P_stop_IC": ic})
        states.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        print(json.dumps(log[-1]), flush=True)
    seconds = time.monotonic() - started
    # recipe rule exactly as struct_lib.train: best from epoch index 2 on, stop after `patience` non-improvements
    best, ic_epoch, bad = -np.inf, -1, 0
    for e in log:
        if e["epoch"] < parent["first_checkpoint_epoch_index"]:
            continue
        if e["P_stop_IC"] > best:
            best, ic_epoch, bad = e["P_stop_IC"], e["epoch"], 0
        else:
            bad += 1
            if bad >= parent["patience"]:
                break
    orig = [e["epoch"] for e in log if e["train_mse"] <= 0.95]
    chosen = {"orig": orig[0] if orig else log[-1]["epoch"], "ic": ic_epoch}
    preds, sel = {}, {}

    def make_predict_day(m):
        def predict_day(sampler, t):
            pos = dict(S.daily_positions(sampler.get_index()))[t]
            with torch.inference_mode():
                return m(torch.as_tensor(sampler[pos], device="cuda:0", dtype=torch.float32)[:, :, :-1]).reshape(-1).cpu().numpy()
        return predict_day
    for rule, epoch in chosen.items():
        model.load_state_dict({k: v.to("cuda:0") for k, v in states[epoch].items()})
        preds[rule] = {b: S.predict(model, S.load_sampler(b, zero_label=True), torch) for b in blocks()}
        sel[rule] = {"selected_epoch": epoch, "state_sha256": S.state_hash(model)}
        if rule == "orig":
            tf = make_predict_day(model)
            tf_result = time_forcing(tf, args.seed)
    for rule in sel:
        sel[rule].update(epochs=log, train_seconds=seconds, threshold=0.95, reached_threshold=bool(orig))
    sel["orig"]["time_forcing"] = tf_result
    return preds, sel, None


def run_cmrnet(args, torch):
    model, summary = S.train(lambda: [S.load_build("identity.py", "def build(base):\n    return base\n")],
                             args.seed, args.out, torch, args.max_epochs)

    def predict_day(sampler, t):
        pos = dict(S.daily_positions(sampler.get_index()))[t]
        with torch.inference_mode():
            return model(torch.as_tensor(sampler[pos], device="cuda:0", dtype=torch.float32)[:, :, :-1]).reshape(-1).cpu().numpy()
    preds = {b: S.predict(model, S.load_sampler(b, zero_label=True), torch) for b in blocks()}
    sel = {k: summary[k] for k in ("selected_epoch", "epochs", "train_seconds", "selected_state_sha256")}
    return {"main": preds}, {"main": sel}, predict_day


def main():
    args = ARGS
    if os.environ.get("XARCH_FIT_CACHE") == "1":  # shared P_fit batches (rsi_engine/xarch/fit_cache.py); same values
        import fit_cache
        fit_cache.install()
    args.out.mkdir(parents=True, exist_ok=False)
    torch = S.paper_imports()
    if args.model != "lgbm":
        S.numerics(torch, S.recipe()["cpu_threads"])
    started = time.monotonic()
    preds, sel, predict_day = {"lgbm": run_lgbm, "gru": run_gru, "master": run_master, "cmrnet": run_cmrnet}[args.model](args, torch)
    result = {"model": args.model, "origin": args.origin, "seed": args.seed, "bundle": str(S.STRUCT),
              "bundle_manifest_sha256": hashlib.sha256((S.STRUCT / "build_manifest.json").read_bytes()).hexdigest(),
              "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "rules": {}}
    for rule, p in preds.items():
        np.savez_compressed(args.out / ("pred_%s.npz" % rule), **{b: v[1] for b, v in p.items()})
        result["rules"][rule] = {"selection": sel[rule], "scores": score_all(p)}
    if predict_day is not None:
        result["rules"]["main"]["time_forcing"] = time_forcing(predict_day, args.seed)
    result["seconds"] = time.monotonic() - started
    (args.out / "result.json").write_text(json.dumps(result, indent=1, default=float))
    # Only the selection window is printed; evaluation-year results are read by the frozen analysis alone.
    print(json.dumps({r: {"P_stop_IC": v["scores"]["P_stop"]["mean_ic"],
                          "epoch": v["selection"].get("selected_epoch", v["selection"].get("best_iteration"))}
                      for r, v in result["rules"].items()}), flush=True)


if __name__ == "__main__":
    main()
