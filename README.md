# ICVerify

ICVerify is a preregistered audit of a narrow question: **when two stock-ranking architectures differ in daily
cross-sectional IC (Pearson correlation of predictions with raw returns), can the difference be verified at a realistic training budget, and where does the
uncertainty come from?** It trains eight models (LightGBM, GRU, MASTER, CMR-Net, TimeMixer, iTransformer, DUET,
LIFT) on two Chinese A-share universes (CSI800, confirmatory; CSI300, descriptive), nine yearly forward origins
(Y2016 to Y2024) and three seeds per cell, and analyses the resulting 540 runs with a frozen, timestamped analysis.

This repository releases:

- the complete code that produced the study, at the original relative paths, so that the frozen files stay
  byte-identical to the preregistered freeze;
- the preregistration, the freeze record and its OpenTimestamps proof;
- the outcome of the single preregistered analysis run, with its logs and pre-analysis checks;
- **the derived dataset**: daily IC of every run (212,586 rows; 540 runs), plus a per-run index, and the daily IC of the
  54 MASTER runs of the public-data replication (`data/daily_ic_pubdata_master/`, 38,652 rows) and the 27 runs of
  the post-hoc MASTER check (`data/daily_ic_posthoc_master_beta2/`);
- scripts that rebuild the market-data provider and the 18 data bundles from public sources and check them
  against the recorded checksums.

No market prices, features, labels, per-stock predictions or model weights are redistributed (see
[docs/DATA.md](docs/DATA.md)).

## Study at a glance

| | |
|---|---|
| Preregistration | `rsi_docs/xmarket/XMARKET_PREREG_v1_20261207.md` (Chinese; the authoritative text) |
| Freeze | commit `927c972` of the authors' working repository, 2026-12-07 17:53 +0800; 12 files hashed in `rsi_results/xmarket/freeze/FREEZE.md` |
| External timestamp | `osf_xmarket_freeze.zip` (sha256 `e48efccd…babbb`), OpenTimestamps proof `osf_xmarket_freeze.zip.ots`, anchored in Bitcoin block 979155. (An OSF registration was planned but OSF project creation was disabled; see deviation 1.) |
| Universes | CSI800 (confirmatory years 2016-2022), CSI300 (descriptive years 2016-2021; exposed to the authors before the study) |
| Origins | Y2016…Y2024. P_fit 2010-01-04 to June 30 of year-1, P_stop July-December of year-1, TEST the calendar year; labels never cross a block boundary |
| Models | LightGBM reference (Qlib official label rule) + two LightGBM sensitivity arms (`lgbm_pilot`, `lgbm_lr005`); GRU, MASTER (rules `orig` and `ic`), CMR-Net, TimeMixer, iTransformer, DUET, LIFT |
| Seeds | {0, 1, 2023} |
| Runs | CSI300 243 + 27 reused pilot runs (GRU, MASTER, CMR-Net on Y2022-Y2024), CSI800 270; no run failed or was excluded |
| Training | 2026-12-07 19:00 to 2026-12-09 11:23 (about 40 h wall clock) on 8x NVIDIA A800-SXM4-80GB, one job per GPU; recorded training time of the 351 neural formal runs sums to about 201 GPU-hours (the 162 LightGBM runs ran on CPU, about 3.5 CPU-hours of recorded time) |
| Analysis | `rsi_engine/xmarket/analyze.py`, run once on 2026-12-09 |

Outcome (preregistration section 7, case **B**): on CSI800 all three noise-structure hypotheses hold. H1: the
seed-specific share of the long-run variance of an architecture difference has median 0.159 (< 0.5). H2: at equal
cost, more evaluation years beat more seeds in 100% of known-truth cells. H3: a single-seed, single-year comparison
makes a false directional claim 10.1% of the time (Wilson 95% [9.2%, 11.1%]) against a nominal 5%. The only
confirmatory model comparison (mean of the seven networks minus LightGBM) is inconclusive: +0.0036,
95% CI [-0.0014, +0.0087], MDE80 0.0072. Full tables: `rsi_results/xmarket/formal_001/README.md` (Chinese),
`decisions.json`, `known_truth.json`. Interpretation limits recorded after the analysis (deviation 3 of the
preregistration) apply to H1-H3.

## Layout

```
.
├── README.md  DATASHEET.md  LICENSE
├── data/
│   ├── daily_ic/                 derived dataset: daily_ic.csv.gz, runs.csv, SHA256SUMS
│   └── provider_checksums/       per-file sha256 of the study's Qlib provider (no data values)
├── docs/
│   ├── DATA.md                   data sources, rebuild procedure, redistribution boundary
│   └── CLOSURE.md                every code file, why it is here, how the import closure was determined
├── environment/                  requirements.txt (exact pins), environment.yml, full pip freeze
├── scripts/                      release tooling written for this repository (not part of the freeze)
├── configs/                      paper_final_hyperparameters.yaml, e3_struct_v3_parent_recipe.json
├── rsi_engine/
│   ├── xmarket/                  the study: origins, build_origin, model_job, lgbm_rule, run_queue, run_formal.sh,
│   │                             check_runs, analyze, stats, bundle_manifest, budget, budget_calibration, tests
│   ├── aprime/                   pilot code the study imports unchanged (origins, model_job, stats, run_queue, build_origin)
│   ├── specpilot/  e3/  e1/  xarch/  seal/   shared libraries imported by the above
├── src/  layers/  qlib_ext/  base_model.py  base_model_qlib.py   model code (repository root copy)
├── AAAI27_Code_and_Data_Supplement_20260729/   paper tree: CMR-Net, dataset class, vendored Qlib 0.9.3.99
├── third_party/qlib_examples/    Qlib's LightGBM Alpha158 workflow config (source of the LightGBM parameters)
├── rsi_docs/xmarket/             preregistration
├── rsi_results/xmarket/          freeze record, analysis outputs; rsi_results/aprime/freeze_001 pilot bundle manifests
└── rsi_runs/xmarket/formal_001/  driver logs and pre-analysis checks
```

Directory names such as `rsi_engine/` and `AAAI27_Code_and_Data_Supplement_20260729/` are kept because the frozen
code refers to them by relative path and records file hashes under these paths.

## Reproducing

Everything below was run from the repository root. The scripts under `scripts/` were written for this release; the
study code itself is unchanged.

### 0. Environment

```bash
conda env create -f environment/environment.yml && conda activate icverify
pip install --no-deps -e AAAI27_Code_and_Data_Supplement_20260729/third_party/qlib   # builds Qlib's Cython ops
bash scripts/make_e3s_paper.sh && export E3S_PAPER="$PWD/.e3s_paper"                # see docs/CLOSURE.md
export PYTHONPATH="$PWD"
```

Python 3.10.13, PyTorch 2.1.1 + CUDA 11.8, LightGBM 4.6.0, pandas 1.5.3, NumPy 1.23.5 (exact pins in
`environment/requirements.txt`).

### 1. Checks that need no data (minutes, CPU)

```bash
python scripts/verify_freeze.py                       # 13 checks: frozen files vs FREEZE.md, timestamped zip
ots verify rsi_results/xmarket/freeze/osf_xmarket_freeze.zip.ots   # optional, needs opentimestamps-client
for t in test_origins test_stats test_bundle_manifest test_check_runs test_budget; do
  python -m rsi_engine.xmarket.$t; done               # known-truth tests of the frozen statistics
```

### 2. Re-run the frozen analysis from the released daily IC (CPU, no market data)

```bash
python scripts/results_from_daily_ic.py --out work/runs   # rebuilds the result.json fields analyze.py reads
python -m rsi_engine.xmarket.check_runs --runs work/runs/formal --pilot-runs work/runs/pilot --excluded work/runs/excluded.json
python -m rsi_engine.xmarket.analyze --runs work/runs/formal --pilot-runs work/runs/pilot --out work/analysis
```

`work/analysis/decisions.json` and `known_truth.json` can be compared with `rsi_results/xmarket/formal_001/`
(see "Verification done for this release" below for the result of this comparison on the authors' machine).

### 3. Rebuild the data (CPU; see docs/DATA.md)

```bash
BUNDLES=/big/disk/bundles PROVIDER=$PWD/work/provider_v3 PYTHON=$(which python) bash scripts/setup_paths.sh --apply
bash scripts/rebuild_data.sh download     # investment_data release 2026-01-06 (sha256-checked; = the study's data)
bash scripts/rebuild_data.sh dev          # cut at 2025-06-30
bash scripts/rebuild_data.sh index        # add CSI100 index sh000903 from the public CSIndex endpoint (no account)
bash scripts/rebuild_data.sh check        # per-file comparison with the study's provider
bash scripts/rebuild_data.sh recipes      # parent recipes vs freeze (needs only the calendar)
BUNDLES=/big/disk/bundles bash scripts/rebuild_data.sh bundles   # 3 pilot + 15 new bundles, compared with bundles.json
```

`setup_paths.sh` links the absolute paths that the frozen code hard-codes (bundle root, v3 recipe, LightGBM config,
provider, interpreter) to your locations; run it without `--apply` to see what it would do.

### 4. Train (GPU)

```bash
# 27 reused pilot runs: CSI300 Y2022-Y2024 = pilot origins T1-T3, GRU/MASTER/CMR-Net, seeds 0, 1, 2023
for m in gru master cmrnet; do for t in T1 T2 T3; do for s in 0 1 2023; do
  python -m rsi_engine.aprime.model_job --model $m --origin $t --seed $s --out rsi_runs/aprime/pilot_001/$m/$t/seed_$s
done; done; done
# formal runs, one origin at a time (needs /dev/shm room for one P_fit cache; tens of GB for CSI800)
GPUS=0,1,2,3,4,5,6,7 bash rsi_engine/xmarket/run_formal.sh csi300 Y2016 Y2017 Y2018 Y2019 Y2020 Y2021 Y2022 Y2023 Y2024
GPUS=0,1,2,3,4,5,6,7 bash rsi_engine/xmarket/run_formal.sh csi800 Y2016 Y2017 Y2018 Y2019 Y2020 Y2021 Y2022 Y2023 Y2024
```

### 5. Check and analyse

```bash
python -m rsi_engine.xmarket.analyze --runs rsi_runs/xmarket/formal_001 --pilot-runs rsi_runs/aprime/pilot_001 --out unused --check-only
python -m rsi_engine.xmarket.check_runs --runs rsi_runs/xmarket/formal_001 --pilot-runs rsi_runs/aprime/pilot_001 --excluded rsi_runs/xmarket/formal_001/excluded.json
python -m rsi_engine.xmarket.analyze --runs rsi_runs/xmarket/formal_001 --pilot-runs rsi_runs/aprime/pilot_001 --excluded rsi_runs/xmarket/formal_001/excluded.json --out work/analysis_rerun
python scripts/export_daily_ic.py --runs rsi_runs/xmarket/formal_001 --pilot-runs rsi_runs/aprime/pilot_001 --out work/daily_ic
```

`analyze.py` refuses to write into an existing output directory; the study's own output is
`rsi_results/xmarket/formal_001/`.

## Public-data replication (addendum P)

A second preregistration (`rsi_docs/xmarket/XMARKET_PREREG_v1_ADDENDUM_PUBDATA_20261211.md`, frozen and timestamped
before any of its runs; proof in `rsi_results/xmarket/pubdata_001/`) rebuilt every input from account-free public
sources (investment_data release 2026-01-06 and the CSIndex CSI100 series) and reran the frozen analysis.
Only the five CSI100 value files changed; a probe showed that only MASTER reads the affected market features, so
its 54 runs were retrained (`data/daily_ic_pubdata_master/`) and the other arms' runs reused. All three replication
criteria hold: the outcome case (B), the CSI800 verdicts of H1-H3, and Family 1 (change 2.3e-6). Code:
`rsi_engine/xmarket/{run_pubdata.sh,probe_compare.py,assemble_runs.py,compare_pubdata.py,fetch_csi100_csindex.py}`;
the only change to frozen code on that branch is the bundle path in `origins.py` (`rsi_docs/xmarket/pubdata_origins.diff`).

## Post-hoc check: MASTER gate temperature on CSI800

The main study ran MASTER with its authors' CSI300 setting (gate temperature 5) in both universes; the original paper
uses 2 on CSI800. A post-hoc check (plan `rsi_docs/xmarket/POSTHOC_MASTER_BETA2_20261212.md`, committed before its
runs; the only code change makes the temperature an environment variable with default 5,
`rsi_docs/xmarket/master_beta2_master_job.diff`) retrained CSI800 MASTER with 2 (27 runs,
`data/daily_ic_posthoc_master_beta2/`) and reran the frozen analysis (`rsi_results/xmarket/master_beta2_001/`). MASTER
minus LightGBM moves from +0.0028 to +0.0039 (undecided); the outcome case and every CSI800 verdict are unchanged.

## Verification done for this release

- All 11 frozen code/manifest files are byte-identical to the freeze commit (`git show 927c972:<path> | sha256sum`)
  and to `FREEZE.md`; the frozen preregistration text is the copy inside the timestamped zip (the repository copy
  carries the three appended deviations, as `FREEZE.md` says). Indirectly frozen dependencies
  (`rsi_engine/xmarket/test_stats.py`, `rsi_engine/aprime/stats.py`, `rsi_engine/specpilot/hac_math.py`,
  `rsi_engine/xarch/exp_a_corrected.py`) are also identical to the freeze commit.
- Every entry module imports from a clean export of this tree, and the five test modules pass
  (`test_origins`, `test_stats`, `test_bundle_manifest`, `test_check_runs`, `test_budget`).
- `configs/e3_struct_v3_parent_recipe.json` re-derives all 18 frozen per-bundle `parent_recipe.json` hashes
  (`scripts/check_parent_recipes.py`, 18/18).
- `scripts/check_provider.py` reports 57,075/57,075 equal files on the study's provider.
- Step 2 was run on the study machine: `check_runs` passes and the frozen `analyze.py`, fed only with
  `data/daily_ic/`, reproduces `rsi_results/xmarket/formal_001/decisions.json` and `known_truth.json`
  **byte for byte** (sha256 `b0432733…` and `e4837772…`; about 9 minutes with 60 worker processes).

## Known gaps

- **Byte-identical market data is not guaranteed.** The CSI100 index series (sh000903) is rebuilt from the public
  CSIndex endpoint, which agrees with the study's Tushare copy to rounding (at most 0.0054 index points); see docs/DATA.md.
- **The private paper copy (`E3S_PAPER`)** used during training was checked on 2026-12-11: its CMR-Net files are
  byte-identical to the ones shipped here (docs/CLOSURE.md).
- The hard-coded absolute paths of the frozen code (listed in `scripts/setup_paths.sh`) need links or a container.
- GPU training need not be bitwise reproducible across hardware, drivers or library versions. The study checked
  same-seed reproducibility on its own machine before training (preregistration sections 0 and 9) and records a
  time-forcing check in every run; a rerun elsewhere should be compared at the level of the daily IC.

## Licenses

- Code written for this study: MIT (`LICENSE`).
- Derived data (`data/daily_ic/`, `data/daily_ic_pubdata_master/`) and checksums (`data/provider_checksums/`):
  Creative Commons Attribution 4.0 International (CC BY 4.0, `data/LICENSE`).
- Third-party code keeps its own license: vendored Qlib (MIT, Microsoft; `AAAI27_Code_and_Data_Supplement_20260729/third_party/qlib/LICENSE`),
  Qlib's example config (`third_party/qlib_examples/`, MIT, from Qlib commit `2e9a00a9`), and baseline model and
  layer code that may be adapted from previously released research software (MASTER, TimeMixer, iTransformer,
  DUET, LIFT); their source comments identify the methods and their original terms continue to apply.
- Market data are not redistributed; they remain under the terms of their sources (chenditc/investment_data,
  Apache-2.0; CSI index data; Tushare for the study's original CSI100 copy).

## Citation

Fengxin Li and Xiaofeng Zhang. ICVerify: Can We Tell Stock-Ranking Models Apart? A Preregistered Audit of
Cross-Sectional IC Comparisons. Under review, 2026.

```bibtex
@misc{li2026icverify,
  author = {Li, Fengxin and Zhang, Xiaofeng},
  title  = {{ICVerify}: Can We Tell Stock-Ranking Models Apart? A Preregistered Audit of Cross-Sectional {IC} Comparisons},
  year   = {2026},
  note   = {Under review},
  url    = {https://github.com/lllfx/ICVerify}
}
```

Contact: Xiaofeng Zhang (corresponding author), Harbin Institute of Technology, Shenzhen.
