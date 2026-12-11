"""Cross-market confirmatory analysis (XMARKET_PREREG_v1, section 5); run once, after every formal run has ended.

Input: the result.json of every run (daily TEST IC per seed).  Runs reused from the pilot are read from --pilot-runs.
All tests are in rsi_engine/xmarket/stats.py.  Three tiers (2026-12-07): the confirmatory tier is CSI800 Y2016-Y2022
(origins.CONFIRMATORY), the only source of confirmatory claims; "descriptive_csi300" repeats every table and the
known-truth layer on CSI300 Y2016-Y2021 (origins.DESCRIPTIVE), years exposed before the study, as a descriptive
consistency check; "all_years" has the comparisons on both universes' nine years and is secondary.

Model comparisons (5.2), daily difference = seed-mean daily IC of one side minus the other, years joined:
  family 1  per universe of the tier, the average of the neural models minus LightGBM; two-sided, Holm over the
            tier's universes (one test in the confirmatory tier)
  family 2  per universe, each neural model minus LightGBM; Holm over all of them (secondary)
  family 3  per universe, every pair of neural models; direction and equivalence within +-0.005, Holm over both
            claims of all pairs (secondary, descriptive)
  MCS       per universe on the eight models' daily losses -IC, 10% level (answers a different question)
Sensitivity (confirmatory years; families 1 and 2 only; reported, never used to choose findings): LightGBM with
learning rate 0.05 as the reference; LightGBM with the pilot's trimmed labels as the reference; MASTER selected by
the validation-IC rule instead of the authors' rule.
Noise structure (5.1):
  H1  per universe, the median over the seven comparisons with LightGBM of the seed-specific share of the long-run
      variance of the seed-mean difference is below 50%
  H2  known-truth layer, planted Delta of +-0.015 and +-0.020, year-constant effect: over the equal-cost design pairs
      the design with more years has the higher correct-decision rate in at least 75% of the cells
      (comparison x Delta x design pair), and the mean rate difference has a Monte Carlo 95% lower bound above 0
  H3  known-truth layer, Delta = 0, one year: with one seed the wrong-claim rate, averaged over the seven comparisons,
      has a Wilson 95% lower bound above 5% in at least one universe; with three seeds its upper bound is at most 7.5%
      in every universe (Wilson intervals with n = replicates: the comparisons share their days)
  H3 is also judged per universe (2026-12-07): both bounds in that universe; the pooled verdict is kept as a summary.
Case (section 7, D7 completed on 2026-12-07): classify() maps the CSI800 verdicts of H1-H3 (True, False or None)
and family 1 to exactly one case, C > E > C1 > A/B, with a per-hypothesis reading; family 1 is reported in every case
and CSI300 never changes the case; see its docstring.
Exclusions (section 4): a neural model with a run that failed twice is left out of that universe as a whole
(--excluded JSON {universe: [model]}); the reference and the sensitivity references cannot be excluded.
Completeness: missing() lists absent result.json files without reading them; --check-only prints that list, and run()
refuses to start, before creating --out, while anything is missing.
Known-truth layer (5.3): per universe and comparison with LightGBM, stats.planted_draw on Y years drawn from the
confirmatory years and k of the seeds; decision = two-sided 5% direction test of that one comparison; correct = a claim
with the sign of the planted Delta; wrong = any claim at Delta = 0, a claim of the opposite sign otherwise.  The
heterogeneous variant adds year deviations equally spaced in [-0.005, +0.005] over the universe's confirmatory years.
A universe is covered only as far as its confirmatory years allow a design.  Replicates: 1000 per cell, 4000 at
Delta = 0 (Monte Carlo standard error about 0.35 points at a 5% rate).
Outputs in --out (must not exist): decisions.json, known_truth.json.  Only verdicts are printed.
Usage: python -m rsi_engine.xmarket.analyze --runs rsi_runs/xmarket/formal_001 --pilot-runs rsi_runs/aprime/pilot_001 \
         --excluded rsi_runs/xmarket/formal_001/excluded.json --out rsi_results/xmarket/formal_001 [--check-only]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from rsi_engine.xmarket import origins as O, stats as X

REFERENCE = "lgbm"
NETS = ("gru", "master", "cmrnet", "timemixer", "itransformer", "duet", "lift")
RULES = {"lgbm": "main", "gru": "main", "master": "orig", "cmrnet": "main", "timemixer": "main",
         "itransformer": "main", "duet": "main", "lift": "main", "lgbm_lr005": "main", "lgbm_pilot": "main"}
SENSITIVITY_REFERENCES = ("lgbm_lr005", "lgbm_pilot")
MASTER_IC = "master@ic"  # data key of MASTER under the validation-IC rule
DELTA, ALPHA = 0.005, 0.05
TRUTHS = (0.0, 0.0025, -0.0025, 0.005, -0.005, 0.010, -0.010, 0.015, -0.015, 0.020, -0.020, 0.030, -0.030)
H2_TRUTHS = (0.015, -0.015, 0.020, -0.020)
H2_PAIRS = (((1, 3), (3, 1)), ((1, 2), (2, 1)), ((2, 3), (3, 2)), ((1, 4), (2, 2)), ((1, 6), (3, 2)), ((1, 6), (2, 3)))
DESIGNS = tuple(sorted({d for pair in H2_PAIRS for d in pair} | {(1, 1), (3, 1)}))  # (seeds, years); pairs: more years first
HETERO_SPAN = 0.005
ZERO_REPS_FACTOR = 4  # Delta = 0 cells get four times the replicates: H3 is a statement about a rate near 5%
W = {}


@dataclass
class Config:
    """The preregistered analysis; the tests build other instances on synthetic and on pilot data."""
    runs: Path
    pilot_runs: Path
    universes: tuple = O.UNIVERSES
    reference: str = REFERENCE
    nets: tuple = NETS
    seeds: tuple = O.SEEDS
    sensitivity_references: tuple = SENSITIVITY_REFERENCES
    confirmatory: dict = field(default_factory=lambda: dict(O.CONFIRMATORY))
    descriptive: dict = field(default_factory=lambda: dict(O.DESCRIPTIVE))  # CSI300, exposed
    all_years: tuple = tuple(O.ORIGINS)
    reps: int = 1000
    workers: int = 60
    excluded: dict = field(default_factory=dict)  # {universe: (neural model, ...)} excluded after two failures

    def path(self, universe, model, origin, seed):
        if O.reused(universe, origin, model, seed):
            return self.pilot_runs / model / O.LEGACY[origin] / ("seed_%d" % seed) / "result.json"
        return self.runs / universe / model / origin / ("seed_%d" % seed) / "result.json"

    def validate(self):
        """Only neural models can be excluded; a failed reference needs the author's decision, not a rule."""
        for u, models in self.excluded.items():
            if u not in self.universes or any(m not in self.nets for m in models):
                raise ValueError("only neural models of a known universe can be excluded: %s %s" % (u, models))
        return self


def nets_of(cfg, universe):
    """The neural models of one universe after the exclusions of prereg section 4 (a model with a run that failed
    twice is left out of that universe as a whole)."""
    return tuple(m for m in cfg.nets if m not in cfg.excluded.get(universe, ()))


def missing(cfg):
    """['<universe>/<model>/<origin>/seed_<s>'] of every expected result.json that does not exist; reads no content."""
    out = []
    for u in cfg.universes:
        for m in (cfg.reference,) + nets_of(cfg, u) + cfg.sensitivity_references:
            for o in cfg.all_years:
                for s in cfg.seeds:
                    if not cfg.path(u, m, o, s).exists():
                        out.append("%s/%s/%s/seed_%d" % (u, m, o, s))
    return out


def load(cfg, universe, model, origin, rule=None):
    """(seeds x days) daily TEST IC and the dates of one cell."""
    rows, dates = [], None
    for s in cfg.seeds:
        r = json.loads(cfg.path(universe, model, origin, s).read_text())
        if r.get("seed") != s or r.get("model") != model:
            raise ValueError("result does not belong to %s/%s/%s/%d" % (universe, model, origin, s))
        sc = r["rules"][rule or RULES[model]]["scores"]["TEST"]
        if dates is not None and sc["dates"] != dates:
            raise ValueError("dates differ between seeds: %s/%s/%s" % (universe, model, origin))
        dates = sc["dates"]
        rows.append(sc["daily_ic"])
    return np.asarray(rows, dtype=float), dates


def load_all(cfg):
    """{universe: {model: {origin: seeds x days}}}; every model of a universe and origin must share its dates."""
    data = {}
    for u in cfg.universes:
        data[u] = {m: {} for m in (cfg.reference,) + nets_of(cfg, u) + cfg.sensitivity_references}
        if "master" in nets_of(cfg, u):
            data[u][MASTER_IC] = {}
        for o in cfg.all_years:
            ref = None
            for m in data[u]:
                data[u][m][o], dates = load(cfg, u, "master", o, "ic") if m == MASTER_IC else load(cfg, u, m, o)
                ref = dates if ref is None else ref
                if dates != ref:
                    raise ValueError("dates differ between models: %s/%s/%s" % (u, m, o))
    return data


def mean_series(cell, years):
    return [cell[o].mean(axis=0) for o in years]


def minus(a, b):
    return [x - y for x, y in zip(a, b)]


def comparisons(cfg, data, years_map, reference=None, swap=None):
    """The three families and the MCS on one tier; years_map = {universe: years} (the tier's universes and years).

    reference and swap ({model: data key}) are for the sensitivity tables; the main analysis leaves them unset."""
    f1, f2, f3, sets = {}, {}, {}, {}
    reference, swap = reference or cfg.reference, swap or {}
    for u, years in years_map.items():
        ref = mean_series(data[u][reference], years)
        present = nets_of(cfg, u)
        nets = {m: mean_series(data[u][swap.get(m, m)], years) for m in present}
        f1[u] = minus([np.mean(day, axis=0) for day in zip(*nets.values())], ref)
        for m in present:
            f2["%s/%s-%s" % (u, m, reference)] = minus(nets[m], ref)
        for a, b in itertools.combinations(present, 2):
            f3["%s/%s-%s" % (u, b, a)] = minus(nets[b], nets[a])
        names = [reference] + list(present)
        res = X.mcs(np.array([-np.concatenate(s) for s in [ref] + list(nets.values())]), alpha=0.10)
        sets[u] = {"set": [names[i] for i in res["set"]], "p": {names[i]: p for i, p in res["p"].items()},
                   "years": list(years)}
    return {"family_1_nets_minus_reference": X.direction_family(f1, ALPHA),
            "family_2_each_net_minus_reference": X.direction_family(f2, ALPHA),
            "family_3_net_pairs": X.pair_family(f3, DELTA, ALPHA), "mcs_10pct": sets}


def sensitivity(cfg, data, years_map):
    out = {}
    cases = {"reference_" + r: {"reference": r} for r in cfg.sensitivity_references}
    if "master" in cfg.nets:
        cases["master_validation_ic_rule"] = {"swap": {"master": MASTER_IC}}
    for name, kw in cases.items():
        res = comparisons(cfg, data, years_map, **kw)
        out[name] = {k: res[k] for k in ("family_1_nets_minus_reference", "family_2_each_net_minus_reference")}
    return out


def h1(cfg, data, years_map):
    out = {}
    for u, years in years_map.items():
        rows = {m: X.seed_share([data[u][m][o] - data[u][cfg.reference][o] for o in years]) for m in nets_of(cfg, u)}
        shares = [r["seed_specific_share"] for r in rows.values()]
        ok = bool(shares) and all(s is not None for s in shares)
        med = float(np.median(np.clip(shares, 0.0, 1.0))) if ok else None  # estimates outside [0, 1] are clipped
        out[u] = {"by_comparison": rows, "median_share": med, "criterion": "median < 0.5",
                  "passed": bool(med < 0.5) if ok else None}
    return out


def truth_job(job):
    u, years, net, k, Y, truth, hetero, reps, seed = job
    cfg, data = W["cfg"], W["data"]
    years = list(years)
    dev = dict(zip(years, np.linspace(-HETERO_SPAN, HETERO_SPAN, len(years)))) if hetero else {}
    rng = np.random.default_rng(seed)
    better = worse = 0
    for _ in range(reps):
        chosen = sorted(rng.choice(len(years), size=Y, replace=False))
        parts = [X.planted_draw(data[u][cfg.reference][years[i]], data[u][net][years[i]], k,
                                truth + dev.get(years[i], 0.0), rng) for i in chosen]
        r = X.direction(parts)
        if r["p"] <= ALPHA:
            better += r["mean"] > 0
            worse += r["mean"] < 0
    correct = None if truth == 0 else (better if truth > 0 else worse) / reps
    wrong = (better + worse if truth == 0 else (worse if truth > 0 else better)) / reps
    return {"universe": u, "comparison": "%s-%s" % (net, cfg.reference), "seeds": k, "years": Y, "truth": truth,
            "heterogeneous": hetero, "claim_better": better / reps, "claim_worse": worse / reps,
            "correct_rate": correct, "wrong_claim_rate": wrong, "reps": reps}


def known_truth(cfg, data, years_map):
    W["cfg"], W["data"] = cfg, data
    grid = [(u, tuple(years), n, k, Y, t, h) for u, years in years_map.items() for n in nets_of(cfg, u)
            for (k, Y) in DESIGNS if Y <= len(years) and k <= len(cfg.seeds) for t in TRUTHS for h in (False, True)]
    jobs = [g + (cfg.reps * (ZERO_REPS_FACTOR if g[5] == 0 else 1), 104729 * (i + 1)) for i, g in enumerate(grid)]
    if cfg.workers > 1:
        with Pool(min(cfg.workers, len(jobs))) as pool:
            return pool.map(truth_job, jobs, chunksize=4)
    return [truth_job(j) for j in jobs]


def h2(cfg, rows, years_map):
    cell = {(r["universe"], r["comparison"], r["seeds"], r["years"], r["truth"]): r for r in rows if not r["heterogeneous"]}
    out = {}
    for u, years in years_map.items():
        diffs, var, used = [], 0.0, []
        for more_years, more_seeds in H2_PAIRS:
            if max(more_years[1], more_seeds[1]) > len(years) or max(more_years[0], more_seeds[0]) > len(cfg.seeds):
                continue
            used.append([list(more_years), list(more_seeds)])
            for n in nets_of(cfg, u):
                for t in H2_TRUTHS:
                    a = cell[(u, "%s-%s" % (n, cfg.reference), more_years[0], more_years[1], t)]
                    b = cell[(u, "%s-%s" % (n, cfg.reference), more_seeds[0], more_seeds[1], t)]
                    pa, pb = a["correct_rate"], b["correct_rate"]
                    diffs.append(pa - pb)
                    var += pa * (1 - pa) / a["reps"] + pb * (1 - pb) / b["reps"]
        if not diffs:
            out[u] = {"passed": None, "design_pairs_more_years_first": []}
            continue
        share, mean = float(np.mean(np.array(diffs) > 0)), float(np.mean(diffs))
        lower = mean - 1.96 * float(np.sqrt(var)) / len(diffs)
        out[u] = {"design_pairs_more_years_first": used, "cells": len(diffs), "share_more_years_better": share,
                  "mean_rate_difference": mean, "monte_carlo_lower95": lower,
                  "criterion": "share >= 0.75 and lower bound > 0", "passed": bool(share >= 0.75 and lower > 0)}
    return out


def h3(cfg, rows, years_map):
    out = {}
    for u in years_map:
        res = {}
        for k in (1, 3):
            sel = [r for r in rows if r["universe"] == u and r["seeds"] == k and r["years"] == 1 and r["truth"] == 0
                   and not r["heterogeneous"]]
            if not sel:
                res[k] = None
                continue
            rate, reps = float(np.mean([r["wrong_claim_rate"] for r in sel])), sel[0]["reps"]
            res[k] = {"wrong_claim_rate": rate, "wilson95": X.wilson(rate * reps, reps),
                      "by_comparison": {r["comparison"]: r["wrong_claim_rate"] for r in sel}}
        passed = (bool(res[1]["wilson95"][0] > 0.05 and res[3]["wilson95"][1] <= 0.075)
                  if res[1] and res[3] else None)  # per universe (2026-12-07): both bounds in this universe
        out[u] = {"one_seed": res[1], "three_seeds": res[3], "passed": passed,
                  "criterion": "Wilson lower > 0.05 with one seed and upper <= 0.075 with three seeds"}
    one = [v["one_seed"]["wilson95"][0] > 0.05 for v in out.values() if v["one_seed"]]
    three = [v["three_seeds"]["wilson95"][1] <= 0.075 for v in out.values() if v["three_seeds"]]
    out["verdict"] = {"one_seed_above_nominal_somewhere": bool(any(one)) if one else None,
                      "three_seeds_near_nominal_everywhere": bool(all(three)) if three else None,
                      "criterion": "the draft's pooled form over the tier's universes (summary only)",
                      "passed": bool(any(one) and all(three)) if one and three else None}
    return out


CONFIRMATORY_UNIVERSE = "csi800"
HYPOTHESES = ("H1", "H2", "H3")
READING = {True: "confirmed", False: "not confirmed", None: "undetermined"}
CLAIMS = {
    "C": "At least two hypotheses are not confirmed on CSI800: no regularity claim; report the noise structure as "
         "observed in the pilot and on CSI300 (exposed, descriptive) together with its boundary.",
    "E": "Claim only the hypotheses confirmed on CSI800; report each undetermined one as undetermined and each failed one "
         "as not confirmed (per-hypothesis reading).",
    "C1": "Claim the two hypotheses confirmed on CSI800 as regularities; report the third as not confirmed.",
    "A": "Noise-structure regularities confirmed on CSI800, plus the map of what this budget can and cannot confirm.",
    "B": "Noise-structure regularities confirmed on CSI800, plus power curves and the budget tool; no ranking of models.",
}
FAMILY_1 = ("family 1 (the average neural model minus LightGBM on CSI800) is reported as the confirmatory model "
            "comparison in every case; the case governs only the claims about H1-H3")


def classify(v):
    """The case of prereg section 7 (D7, completed on 2026-12-07; CSI800 is the only confirmatory universe).

    Each of H1-H3 on CSI800 is True, False or None (undetermined).  The first matching row decides:
      C   two or more False
      E   any None
      C1  exactly one False
      A   all three True and family 1 not inconclusive
      B   all three True and family 1 inconclusive
    per_hypothesis gives the reading of each hypothesis (confirmed / not confirmed / undetermined), which the claim of
    every case follows; CSI300 (exposed) is described alongside and never changes the case."""
    r = {h: v[h].get(CONFIRMATORY_UNIVERSE) for h in HYPOTHESES}
    failed = sum(x is False for x in r.values())
    if failed >= 2:
        case = "C"
    elif any(x is None for x in r.values()):
        case = "E"
    elif failed == 1:
        case = "C1"
    elif v["family_1"].get(CONFIRMATORY_UNIVERSE) != "inconclusive":
        case = "A"
    else:
        case = "B"
    return {"case": case, "claim": CLAIMS[case], "per_hypothesis": {h: READING[x] for h, x in r.items()},
            "family_1": FAMILY_1}


def tier(cfg, data, years_map):
    """(decisions part, known-truth part) of one tier."""
    dec = {"comparisons": comparisons(cfg, data, years_map), "sensitivity": sensitivity(cfg, data, years_map),
           "H1_seed_share": h1(cfg, data, years_map)}
    rows = known_truth(cfg, data, years_map)
    tru = {"H2_years_versus_seeds": h2(cfg, rows, years_map), "H3_single_seed_error": h3(cfg, rows, years_map),
           "rows": rows}
    return dec, tru


def run(cfg, out):
    cfg.validate()
    absent = missing(cfg)
    if absent:  # checked before the output directory is created, so a refused analysis can still be run once
        raise SystemExit("missing runs (exclude them under the prereg rule or finish them first):\n  " + "\n  ".join(absent))
    out.mkdir(parents=True, exist_ok=False)
    data = load_all(cfg)
    conf_dec, conf_tru = tier(cfg, data, cfg.confirmatory)
    desc_dec, desc_tru = tier(cfg, data, cfg.descriptive)
    decisions = {"confirmatory": conf_dec["comparisons"], "sensitivity": conf_dec["sensitivity"],
                 "H1_seed_share": conf_dec["H1_seed_share"], "descriptive_csi300": desc_dec,
                 "all_years": comparisons(cfg, data, {u: cfg.all_years for u in cfg.universes}),
                 "settings": {"universes": list(cfg.universes), "reference": cfg.reference, "nets": list(cfg.nets),
                              "seeds": list(cfg.seeds), "confirmatory_years": {u: list(v) for u, v in cfg.confirmatory.items()},
                              "descriptive_years": {u: list(v) for u, v in cfg.descriptive.items()},
                              "excluded": {u: list(v) for u, v in cfg.excluded.items()},
                              "delta": DELTA, "alpha": ALPHA}}
    (out / "decisions.json").write_text(json.dumps(decisions, indent=1))
    truth = dict(conf_tru, descriptive_csi300=desc_tru, designs=DESIGNS, truths=TRUTHS, reps=cfg.reps)
    (out / "known_truth.json").write_text(json.dumps(truth, indent=1))
    return decisions, truth


def _hyps(dec, tru):
    h3_rows = tru["H3_single_seed_error"]
    return {"H1": {u: x["passed"] for u, x in dec["H1_seed_share"].items()},
            "H2": {u: x["passed"] for u, x in tru["H2_years_versus_seeds"].items()},
            "H3": {u: x["passed"] for u, x in h3_rows.items() if u != "verdict"},
            "H3_pooled": h3_rows["verdict"]["passed"]}


def verdicts(decisions, truth):
    v = {"family_1": {u: x["state"] for u, x in decisions["confirmatory"]["family_1_nets_minus_reference"].items()}}
    v.update(_hyps(decisions, truth))
    desc_dec, desc_tru = decisions["descriptive_csi300"], truth["descriptive_csi300"]
    d = {"family_1": {u: x["state"] for u, x in desc_dec["comparisons"]["family_1_nets_minus_reference"].items()}}
    d.update(_hyps(desc_dec, desc_tru))
    v["descriptive_csi300"] = d
    v["case"] = classify(v)
    return v


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--pilot-runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--excluded", type=Path, help="JSON {universe: [model, ...]} of runs excluded after two failures")
    ap.add_argument("--check-only", action="store_true", help="list missing result.json files and stop; reads no scores")
    args = ap.parse_args()
    excluded = {}
    if args.excluded and args.excluded.exists():
        excluded = {u: tuple(m) for u, m in json.loads(args.excluded.read_text()).items()}
    cfg = Config(runs=args.runs, pilot_runs=args.pilot_runs, workers=args.workers, excluded=excluded).validate()
    if args.check_only:
        absent = missing(cfg)
        print(json.dumps({"missing": absent, "excluded": {u: list(m) for u, m in excluded.items()}}, indent=1))
        raise SystemExit(1 if absent else 0)
    decisions, truth = run(cfg, args.out)
    print(json.dumps(verdicts(decisions, truth), indent=1))


if __name__ == "__main__":
    main()
