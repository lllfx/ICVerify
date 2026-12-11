"""Known-truth checks of rsi_engine/xmarket/stats.py and analyze.py on synthetic data (XMARKET_PREREG_v1, section 10).

1. direction(): on AR(1) differences over three joined years, the two-sided 5% test rejects a true zero about 5% of
   the time and a large effect almost always; no HAC term crosses a year boundary.
2. direction_family(): with three true zeros the family-wise rate of any claim stays near or below 5%.
3. pair_family(): no "within delta" claim when the effect is twice delta; direction claims at zero stay rare.
4. planted_draw(): the mean of the generated differences equals the planted Delta (centring is exact in expectation).
5. seed_share(): recovers a planted split between common and seed-specific noise; year means do not count as noise.
6. analyze.run(): end to end on synthetic result.json files in the layout of the formal runs, including the runs read
   from the pilot directory; with a planted advantage of the neural models family 1 says "better" in both universes,
   and the outputs have every table.
7. classify(): every one of the 3^3 CSI800 verdict combinations (x family 1 state) maps to exactly one D7 case with
   a claim and a per-hypothesis reading; family 1 is reported in every case.
8. exclusion: a missing run is listed by missing() and the analysis refuses to start; with the model excluded in that
   universe it is left out of every family, H1, the known-truth layer and the MCS of that universe only.
Tiers (2026-12-07): confirmatory = CSI800 Y2016-Y2022; descriptive_csi300 = CSI300 Y2016-Y2021 (exposed before the
study); all_years = both universes, nine years.
Usage: python -m rsi_engine.xmarket.test_stats [--reps 400]
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import tempfile

import numpy as np

from rsi_engine.xmarket import analyze as A, origins as O, stats as X

T, PHI, SD = 237, 0.6, 0.10


def ar1(rng, n, phi=PHI, sd=SD):
    e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n + 100)
    x = np.zeros_like(e)
    for t in range(1, len(e)):
        x[t] = phi * x[t - 1] + e[t]
    return x[100:]


def years(rng, mean, n=3):
    return [ar1(rng, T) + mean for _ in range(n)]


def check_direction(rng, reps):
    size = np.mean([X.direction(years(rng, 0.0))["p"] <= 0.05 for _ in range(reps)])
    power = np.mean([X.direction(years(rng, 0.05))["p"] <= 0.05 for _ in range(reps // 4)])
    assert size <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / reps) + 0.02, size  # HAC tests are slightly liberal at this length
    assert power >= 0.95, power
    vals, pos = X.join([np.zeros(5), np.zeros(7)])
    assert len(vals) == 12 and pos[5] - pos[4] == X.GAP + 1 > X.LAGS and (np.diff(pos) > 0).all()
    return {"size": float(size), "power_at_0.05": float(power)}


def check_families(rng, reps):
    any_claim = np.mean([any(v["state"] != "inconclusive" for v in
                             X.direction_family({k: years(rng, 0.0) for k in "abc"}).values()) for _ in range(reps)])
    assert any_claim <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / reps) + 0.03, any_claim
    within = direction = 0
    for _ in range(reps // 2):
        res = X.pair_family({"far": years(rng, 0.010), "zero": years(rng, 0.0)}, 0.005)
        within += res["far"]["within_delta"]
        direction += res["zero"]["state"] != "inconclusive"
    assert within / (reps // 2) <= 0.05 and direction / (reps // 2) <= 0.10, (within, direction)
    res = X.pair_family({"same": [ar1(rng, T, sd=0.01) for _ in range(6)]}, 0.005)["same"]
    assert res["within_delta"] and res["state"] == "inconclusive", res  # a tight zero is recognised as within delta
    return {"family_any_claim_at_zero": float(any_claim), "within_delta_when_far": within / (reps // 2)}


def check_planted(rng, reps):
    Xa = np.array([ar1(rng, T) + 0.03 + 0.01 * s for s in range(3)])
    Xb = np.array([ar1(rng, T) + 0.05 - 0.01 * s for s in range(3)])
    out = {}
    for k in (1, 3):
        m = np.mean([X.planted_draw(Xa, Xb, k, 0.012, rng).mean() for _ in range(reps * 5)])
        assert abs(m - 0.012) < 4 * SD / np.sqrt(T * reps * 5) * 3, (k, m)
        out["mean_k%d" % k] = float(m)
    return out


def check_seed_share(rng):
    S, n = 3, 20000
    out = {}
    for sd_seed, target in ((0.05, None), (0.0, 0.0)):
        common = ar1(rng, n, sd=0.10)
        Xs = np.array([common + (ar1(rng, n, sd=sd_seed) if sd_seed else 0.0) for _ in range(S)])
        half = n // 2
        res = X.seed_share([Xs[:, :half] + 0.5, Xs[:, half:] - 0.5])  # very different year means
        truth = (sd_seed ** 2 / S) / (0.10 ** 2 + sd_seed ** 2 / S)  # same AR(1) shape: shares of variance = of lrv
        assert abs(res["seed_specific_share"] - truth) < 0.03, (res, truth)
        out["planted_%.3f" % truth] = res["seed_specific_share"]
    return out


def synth(rng, tmp, days=30):
    """Synthetic result.json files in the layout of the formal runs (pilot runs under the pilot directory)."""
    models = (A.REFERENCE,) + A.NETS + A.SENSITIVITY_REFERENCES
    runs, pilot = Path(tmp) / "runs", Path(tmp) / "pilot"
    cfg = A.Config(runs=runs, pilot_runs=pilot, reps=6, workers=1)
    for u in cfg.universes:
        for o in cfg.all_years:
            dates = ["%s-%03d" % (o, i) for i in range(days)]
            common = ar1(rng, days, sd=0.08)
            for m in models:
                for s in cfg.seeds:
                    ic = common + rng.normal(0, 0.01, days) + (0.0 if m.startswith("lgbm") else 0.08)
                    f = cfg.path(u, m, o, s)
                    f.parent.mkdir(parents=True, exist_ok=True)
                    scores = {"TEST": {"dates": dates, "daily_ic": list(ic), "mean_ic": float(ic.mean())}}
                    rules = {A.RULES[m]: {"scores": scores}}
                    if m == "master":  # the validation-IC rule of the sensitivity table: a clearly worse series
                        worse = {"TEST": dict(scores["TEST"], daily_ic=list(ic - 0.5))}
                        rules["ic"] = {"scores": worse}
                    f.write_text(json.dumps({"model": m, "seed": s, "rules": rules}))
    return cfg


def run_small(cfg, out):
    saved = A.TRUTHS
    A.TRUTHS = (0.0,) + A.H2_TRUTHS  # the full grid is not needed to exercise the code path
    try:
        return A.run(cfg, out)
    finally:
        A.TRUTHS = saved


def check_classify():
    """D7 (completed 2026-12-07): CSI800 alone decides; family 1 never changes the noise-structure case except A/B."""
    T, F, N = True, False, None

    def v(h1=T, h2=T, h3=T, f1="inconclusive"):
        return {"H1": {"csi800": h1}, "H2": {"csi800": h2}, "H3": {"csi800": h3}, "family_1": {"csi800": f1}}
    assert A.classify(v())["case"] == "B"
    assert A.classify(v(f1="better"))["case"] == "A"
    assert A.classify(v(h2=F))["case"] == "C1"
    assert A.classify(v(h1=F, h3=F))["case"] == "C"
    assert A.classify(v(h1=F, h2=F, h3=N))["case"] == "C"  # two failures decide before an undetermined one
    assert A.classify(v(h3=N))["case"] == "E"
    assert A.classify(v(h1=F, h3=N))["case"] == "E"
    res = A.classify(v(h1=F, h2=N))
    assert res["per_hypothesis"] == {"H1": "not confirmed", "H2": "undetermined", "H3": "confirmed"}, res
    assert "no regularity claim" in A.classify(v(h1=F, h3=F))["claim"]
    seen = {}
    for h1, h2, h3 in itertools.product((T, F, N), repeat=3):
        for f1 in ("inconclusive", "better", "worse"):
            res = A.classify(v(h1, h2, h3, f1))
            assert res["case"] in {"A", "B", "C", "C1", "E"} and res["claim"], res
            assert set(res["per_hypothesis"]) == {"H1", "H2", "H3"}
            assert "family 1" in res["family_1"]  # family 1 is reported in every case
            seen[res["case"]] = seen.get(res["case"], 0) + 1
    assert set(seen) == {"A", "B", "C", "C1", "E"}, seen
    return seen


def check_exclusion(rng):
    with tempfile.TemporaryDirectory() as tmp:
        cfg = synth(rng, tmp)
        cfg.path("csi800", "duet", "Y2017", 1).unlink()
        assert A.missing(cfg) == ["csi800/duet/Y2017/seed_1"], A.missing(cfg)
        try:
            run_small(cfg, Path(tmp) / "out0")
            raise AssertionError("analysis ran with a missing run")
        except SystemExit:
            pass
        assert not (Path(tmp) / "out0").exists()  # a refused analysis does not use up its output directory
        cfg.excluded = {"csi800": ("duet",)}
        assert A.missing(cfg) == []
        decisions, truth = run_small(cfg, Path(tmp) / "out1")
        conf, desc = decisions["confirmatory"], decisions["descriptive_csi300"]["comparisons"]
        assert len(conf["family_2_each_net_minus_reference"]) == 6 and len(conf["family_3_net_pairs"]) == 15
        assert len(desc["family_2_each_net_minus_reference"]) == 7 and len(desc["family_3_net_pairs"]) == 21
        assert "duet" not in conf["mcs_10pct"]["csi800"]["set"] and "duet" not in conf["mcs_10pct"]["csi800"]["p"]
        assert "duet" not in decisions["H1_seed_share"]["csi800"]["by_comparison"]
        assert "duet" in decisions["descriptive_csi300"]["H1_seed_share"]["csi300"]["by_comparison"]
        assert not any(r["comparison"].startswith("duet-") for r in truth["rows"])
        assert any(r["comparison"].startswith("duet-") for r in truth["descriptive_csi300"]["rows"])
        assert decisions["settings"]["excluded"] == {"csi800": ["duet"]}
        try:
            A.Config(runs=cfg.runs, pilot_runs=cfg.pilot_runs, excluded={"csi300": ("lgbm",)}).validate()
            raise AssertionError("the reference was accepted as an exclusion")
        except ValueError:
            pass
        return {"excluded_family_2": len(conf["family_2_each_net_minus_reference"])}


def check_end_to_end(rng):
    with tempfile.TemporaryDirectory() as tmp:
        cfg = synth(rng, tmp)
        runs, pilot = cfg.runs, cfg.pilot_runs
        assert (pilot / "gru/T1/seed_0/result.json").exists() and not (runs / "csi300/gru/Y2022").exists()
        assert (runs / "csi300/lgbm/Y2022/seed_0/result.json").exists() and (runs / "csi800/gru/Y2022").exists()
        decisions, truth = run_small(cfg, Path(tmp) / "out")
        v = A.verdicts(decisions, truth)
        assert v["family_1"] == {"csi800": "better"}, v
        assert set(v["H1"]) == set(v["H2"]) == set(v["H3"]) == {"csi800"} and "H3_pooled" in v, v
        assert v["H1"]["csi800"] is not None and v["case"]["case"] in {"A", "B", "C", "C1", "E"}, v
        d = v["descriptive_csi300"]
        assert d["family_1"] == {"csi300": "better"} and set(d["H1"]) == set(d["H2"]) == set(d["H3"]) == {"csi300"}, d
        conf = decisions["confirmatory"]
        assert conf["family_1_nets_minus_reference"]["csi800"]["years"] == 7 and "csi300" not in conf["mcs_10pct"]
        desc = decisions["descriptive_csi300"]["comparisons"]
        assert desc["family_1_nets_minus_reference"]["csi300"]["years"] == 6
        assert decisions["all_years"]["family_1_nets_minus_reference"]["csi300"]["years"] == 9
        assert decisions["all_years"]["family_1_nets_minus_reference"]["csi800"]["years"] == 9
        assert len(conf["family_2_each_net_minus_reference"]) == 7 and len(conf["family_3_net_pairs"]) == 21
        assert "lgbm" not in conf["mcs_10pct"]["csi800"]["set"]
        sens = decisions["sensitivity"]
        assert set(sens) == {"reference_lgbm_lr005", "reference_lgbm_pilot", "master_validation_ic_rule"}
        assert "csi800/gru-lgbm_lr005" in sens["reference_lgbm_lr005"]["family_2_each_net_minus_reference"]
        main_master = conf["family_2_each_net_minus_reference"]["csi800/master-lgbm"]["mean"]
        ic_master = sens["master_validation_ic_rule"]["family_2_each_net_minus_reference"]["csi800/master-lgbm"]["mean"]
        assert abs((main_master - ic_master) - 0.5) < 1e-9, (main_master, ic_master)  # the other rule's series is read
        assert "csi300/gru-lgbm_lr005" in \
            decisions["descriptive_csi300"]["sensitivity"]["reference_lgbm_lr005"]["family_2_each_net_minus_reference"]
        pairs = {u: len(x["design_pairs_more_years_first"]) for u, x in truth["H2_years_versus_seeds"].items()}
        assert pairs == {"csi800": 6}, pairs
        dpairs = {u: len(x["design_pairs_more_years_first"])
                  for u, x in truth["descriptive_csi300"]["H2_years_versus_seeds"].items()}
        assert dpairs == {"csi300": 6}, dpairs
        assert {r["universe"] for r in truth["rows"]} == {"csi800"}
        assert {r["universe"] for r in truth["descriptive_csi300"]["rows"]} == {"csi300"}
        zero = [r for r in truth["rows"] if r["truth"] == 0]
        assert zero and all(r["reps"] == cfg.reps * A.ZERO_REPS_FACTOR for r in zero)
        assert (Path(tmp) / "out/decisions.json").exists() and (Path(tmp) / "out/known_truth.json").exists()
        return v


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=400)
    args = ap.parse_args()
    rng = np.random.default_rng(20261202)
    out = {"direction": check_direction(rng, args.reps), "families": check_families(rng, args.reps),
           "planted_draw": check_planted(rng, args.reps), "seed_share": check_seed_share(rng),
           "end_to_end": check_end_to_end(rng), "classify": check_classify(), "exclusion": check_exclusion(rng)}
    print(json.dumps(out, indent=1))
    print("all checks passed")


if __name__ == "__main__":
    main()
