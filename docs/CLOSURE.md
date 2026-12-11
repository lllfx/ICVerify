# Code closure: what is in this repository and why

All study code was exported from the authors' working repository at commit `a472a6e` (branch of the study, two
days after the freeze commit `927c972`) with `git archive`, keeping relative paths. One file was not under version
control there and was copied from the working tree: `AAAI27_Code_and_Data_Supplement_20260729/qlib_ext/SpecPilotPOnlyDataset.py`
(sha256 `24797af0…7f8fe`; the same hash is recorded in the pilot bundle manifests
`rsi_results/aprime/freeze_001/build_manifest_T*.json`, which shows it is the file the bundles were built with).

## How the closure was determined

1. Static scan: a parser walked the `import` / `from … import` statements (including function-level imports) of the
   entry modules, resolving them against the search path the code builds at run time (`AAAI27_Code_and_Data_Supplement_20260729`,
   its `third_party/qlib`, `rsi_engine/e3`, `rsi_engine/xarch`, the repository root), and added every file that
   resolved. Entry modules: every `rsi_engine/xmarket/*.py` except the US-data modules (`us_data*.py`,
   `us_diag.py`, their tests), `rsi_engine/xarch/fit_cache.py` (run as a script by `run_formal.sh`), the four model
   files `model_job.py` loads by file path (`src/TimeMixer.py`, `src/iTransformer.py`, `src/duet.py`, `src/LIFT.py`),
   `src/master.py` (loaded by path by `rsi_engine/xarch/master_job.py`), the dataset class (loaded by
   `module_path`), and the provider builders.
2. Smoke import on the study machine against a clean export of this tree (no access to the original repository on
   `sys.path`): every entry module of `rsi_engine/xmarket` imports; `struct_lib.paper_imports()` followed by loading
   the five model files, CMR-Net, the Qlib Alpha158 handler and the dataset class succeeds; the five test modules
   pass. The list of files actually loaded was recorded and agrees with the static scan.
3. Dynamic paths were read from the code: `importlib` loads by path, `subprocess` calls (`run_queue` starts
   `python -m rsi_engine.xmarket.model_job`; `run_formal.sh` runs `rsi_engine/xarch/fit_cache.py`), Qlib
   `module_path` strings, and environment-variable defaults (`E3S_PAPER`, `E3S_DATA`).

## Files

Study (`rsi_engine/xmarket/`): `origins.py`, `build_origin.py`, `model_job.py`, `lgbm_rule.py`, `run_queue.py`,
`run_formal.sh`, `check_runs.py`, `analyze.py`, `stats.py`, `bundle_manifest.py`, `budget.py`,
`budget_calibration.py`, `__init__.py`, tests `test_origins.py`, `test_stats.py`, `test_bundle_manifest.py`,
`test_check_runs.py`, `test_budget.py`. Not included: `README.md` of that directory (internal development log),
`us_data.py`, `us_data_massive.py`, `us_diag.py`, `test_us_data*.py` (the abandoned US universe; prereg appendix A).

Imported libraries:

| file | imported by | role |
|---|---|---|
| `rsi_engine/aprime/origins.py`, `stats.py`, `model_job.py`, `run_queue.py`, `__init__.py` | xmarket origins/stats/model_job/run_queue | pilot code reused unchanged: block rule, HAC tests and MCS, GRU/MASTER/CMR-Net runners and scoring, GPU queue helpers |
| `rsi_engine/aprime/build_origin.py` | (entry) | builds the CSI300 Y2022-Y2024 bundles (pilot origins T1-T3) |
| `rsi_engine/specpilot/data_contract.py`, `hac_math.py`, `fixed_evaluator.py`, `build_p_only_data.py` | origins, stats, build_origin | calendar/label rules, prewhitened Newey-West, fixed scoring references, provider snapshot |
| `rsi_engine/specpilot/complete_market_index.py` | (entry) | adds the CSI100 index to the provider |
| `rsi_engine/seal/build_dev_provider.py` | (entry) | cuts the Qlib bundle at 2025-06-30 |
| `rsi_engine/e3/struct_lib.py`, `struct_job.py`, `exp_a_v2.py`, `exp_a_power.py`, `exp_a_split.py`, `__init__.py` | aprime/model_job, xarch | training loop, recipe, sampler loading, scoring |
| `rsi_engine/e1/rules.py`, `__init__.py` | e3 | label/rule helpers |
| `rsi_engine/xarch/fit_cache.py`, `master_job.py`, `exp_a_corrected.py`, `exp_a_master.py` | model_job, aprime/stats, run_formal.sh | shared P_fit cache in /dev/shm, MASTER runner, corrected exp-A statistics |
| `src/master.py`, `src/TimeMixer.py`, `src/iTransformer.py`, `src/duet.py`, `src/LIFT.py` | model_job / master_job (by path) | the baseline networks |
| `base_model.py` (root copy) | fallback for `from base_model import SequenceModel` | identical to the paper-tree copy (sha256 `e05f08db…`, the hash recorded in the baseline runs); the root copies of `src/DownGate*.py` and `base_model_qlib.py` are not shipped because the paper-tree copies are the ones on the path at training time |
| `layers/` (11 files) | the four new baselines | used at training time (the run records list these exact files and hashes) |
| `qlib_ext/__init__.py`, `MASTERTSDatasetH_close.py` | dataset class | MASTER-style dataset with market and close features |
| `configs/paper_final_hyperparameters.yaml` | model_job, test_origins | learning rates and structures (sha256 `c3ecc6d9…`, recorded in every baseline run) |
| `configs/e3_struct_v3_parent_recipe.json` | build_origin (via hard-coded path) | frozen CMR-Net v3 training recipe; verified by re-deriving all 18 frozen bundle recipes |
| `AAAI27_Code_and_Data_Supplement_20260729/src/DownGate*.py`, `base_model*.py` | struct_lib (paper tree) | CMR-Net and its training helpers |
| `AAAI27_Code_and_Data_Supplement_20260729/qlib_ext/` | build_origin (`module_path`) | `SpecPilotPOnlyDataset` |
| `AAAI27_Code_and_Data_Supplement_20260729/third_party/qlib/` (261 files, whole package) | everything | vendored pyqlib 0.9.3.99 (Qlib commit `fbd067c0`), MIT; included whole because Qlib resolves handlers and processors by name at run time |
| `third_party/qlib_examples/workflow_config_lightgbm_Alpha158.yaml` | aprime/model_job (hard-coded path) | source of the LightGBM parameters (Qlib example, commit `2e9a00a9`) |

External packages imported: numpy, pandas, scipy, torch, lightgbm, PyYAML, tqdm, einops, easydict, plus Qlib's own
dependencies (dill, joblib, filelock, mlflow, redis, python-redis-lock, python-socketio, requests, packaging,
typing_extensions, …). Exact versions: `environment/requirements.txt`.

## Two copies of the model code, and the paper tree (`E3S_PAPER`)

In the authors' repository some model files exist twice: at the root (`src/`, `layers/`, `base_model*.py`) and in the
paper tree `AAAI27_Code_and_Data_Supplement_20260729/`. Which one runs depends on `sys.path`:

- `struct_lib.paper_imports()` puts `E3S_PAPER` and `E3S_PAPER/third_party/qlib` first. During the study
  `E3S_PAPER` was a private copy of the paper code outside the repository (default path in the code:
  `/data/rsi_export/e3_struct/paper`). CMR-Net (`src.DownGate_static`), `base_model_qlib` and Qlib came from it.
- The run records of the four new baselines (`selection.imported_sha256` in each `result.json`) show that `layers/*`
  came from the **repository root** and `base_model.py` from the private copy (sha256 `e05f08db…`, identical to
  both copies here). So the private copy had no `layers/` package.
- Root `layers/linear_extractor_cluster.py` and `layers/linear_pattern_extractor.py` (used by DUET) differ from the
  paper-tree copies, so pointing `E3S_PAPER` at `AAAI27_Code_and_Data_Supplement_20260729` directly would change
  DUET. `scripts/make_e3s_paper.sh` therefore builds `.e3s_paper/` with the paper tree's `base_model*.py`,
  `src/DownGate*.py` and `third_party/` only. (The paper-tree `layers/` is not shipped for this reason.)
- **Not verified:** that the private copy's `src/DownGate_static.py`, `src/DownGate.py` and `base_model_qlib.py`
  are the paper-tree versions (sha256 `e2bd165f…`, `002a67e7…`, `a2b8f921…`) rather than the root versions
  (`ed7552dd…`, `11e62888…`, `c03e5dba…`). Supporting evidence: earlier committed CMR-Net run summaries of the
  same project record the paper-tree hashes. The authors can settle it with
  `sha256sum <E3S_PAPER>/src/DownGate_static.py <E3S_PAPER>/src/DownGate.py <E3S_PAPER>/base_model_qlib.py`.

## Hard-coded absolute paths in the code (configuration defaults, kept unchanged)

| path | where | handled by |
|---|---|---|
| `/data/rsi_export/xmarket`, `/data/rsi_export/aprime` | `xmarket/origins.py`, `aprime/model_job.py` | `scripts/setup_paths.sh` |
| `/data/rsi_export/e3_struct_v3/evaluator/parent_recipe.json` | `xmarket/build_origin.py`, `aprime/build_origin.py` | `setup_paths.sh` -> `configs/e3_struct_v3_parent_recipe.json` |
| `/data/rsi_export/e3_struct_v3/evaluator` | default of `E3S_DATA` in `xarch/*.py`, `e3/exp_a_*.py` (overridden by `model_job`) | not needed |
| `/data/rsi_export/e3_struct/paper` | default of `E3S_PAPER` | `export E3S_PAPER=…/.e3s_paper` |
| `/data/MASTER_copy/rsi_runs/specpilot_v2_data/provider_v3` | `aprime/origins.py` `PROVIDER` | `--provider`, or `setup_paths.sh` |
| `/root/mambaforge/envs/mamba_qlib_26/bin/python` | `xmarket/run_formal.sh`, `aprime/run_queue.py` | `setup_paths.sh` |
| `/hyz/hyz/StockResearch/qlib/examples/benchmarks/LightGBM/workflow_config_lightgbm_Alpha158.yaml` | `aprime/model_job.py` | `setup_paths.sh` -> `third_party/qlib_examples/` |
| `/root/.qlib/qlib_data/cn_data` | default `--source` of `seal/build_dev_provider.py` | `--source` |
| `/dev/shm/xmarket_<u>_<o>`, `/dev/shm/aprime_<o>` | `run_queue.py`, `run_formal.sh` | needs a large `/dev/shm` |
| `/home/agent/paper`, `/home/agent/data/struct` | defaults in `e3/struct_lib.py` (an agent container of an earlier project) | always overridden |

## Not resolved / caveats

- The private `E3S_PAPER` copy, see above.
- The exact commands that produced the source Qlib bundle (docs/DATA.md).
- `result.json` records `code_sha256` keyed by file name, so `rsi_engine/xmarket/model_job.py` and
  `rsi_engine/aprime/model_job.py` collide and only the latter's hash (`f2b449de…`, equal to the file here) is kept.
- Qlib's Cython extensions (`qlib/data/_libs/rolling`, `expanding`) are built from the shipped `.pyx` by
  `pip install -e` (or `python setup.py build_ext --inplace`); the study machine used the same build of the same
  sources.
