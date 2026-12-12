# Datasheet: ICVerify daily IC

Following Gebru et al., "Datasheets for Datasets" (2021). Covers `data/daily_ic/`.

## Motivation

**For what purpose was the dataset created?** To make the evidence of a preregistered audit of architecture
comparisons in stock ranking reusable. The audit asks whether differences in daily cross-sectional IC (Pearson correlation of predictions with raw five-day returns) between
eight models can be verified at a realistic budget (seeds x evaluation years) and how the uncertainty splits into a
component shared by all seeds and a seed-specific component. The daily IC series are the complete input of the
frozen analysis (`rsi_engine/xmarket/analyze.py`), so the analysis can be rerun, extended (other tests, other
budgets, other noise models) or used to calibrate power calculations without GPU training or market data.

**Who created it and who funded it?** The ICVerify authors (names withheld in this draft). Funding: TBD by the
authors.

## Composition

**What do the instances represent?** One instance is one (run, evaluation block, trading day): the Spearman rank
correlation, across the stocks of the universe that day, between a model's prediction and the realised 5-session
forward return label `Ref($close, -5) / Ref($close, -1) - 1`, computed against a fixed scoring reference written
before any prediction existed (`*_reference.json` in each data bundle).

**How many instances?** 212,586 rows from 540 runs: 141,372 TEST rows and 71,214 P_stop (validation) rows.

| universe | runs | of which reused pilot runs | evaluation years (TEST) |
|---|---|---|---|
| CSI800 | 270 | 0 | 2016-2024 (confirmatory: 2016-2022) |
| CSI300 | 270 | 27 (GRU, MASTER, CMR-Net on 2022-2024) | 2016-2024 (descriptive: 2016-2021) |

Models: `lgbm` (reference), `lgbm_pilot`, `lgbm_lr005` (sensitivity arms), `gru`, `master`, `cmrnet`,
`timemixer`, `itransformer`, `duet`, `lift`. Seeds 0, 1, 2023. MASTER has two rows per day (rules `orig`, the
author's stopping rule used in the main analysis, and `ic`, validation-IC selection).

**Files.**

- `daily_ic.csv.gz`: columns `universe` (csi300, csi800), `model`, `rule` (main, orig, ic), `origin` (Y2016…Y2024;
  the TEST block is that calendar year), `seed`, `source` (formal, pilot), `block` (TEST, P_stop), `date`
  (YYYY-MM-DD), `daily_ic` (float64, written with `repr`). Sorted by universe, model, origin, seed, rule, block,
  date. CSV is the canonical file (gzip with a zero timestamp, so it is byte-reproducible).
- `daily_ic.parquet`: the same table (zstd, `seed` int32, `daily_ic` float64), converted from the CSV with
  pandas/pyarrow; values are identical.
- `runs.csv`: one row per run: rules present, selected epoch (networks) or best boosting round (LightGBM),
  recorded training seconds, sha256 of the run's original `result.json`, sha256 of the data-bundle manifest it was
  trained on (links each run to `rsi_results/xmarket/freeze/bundles.json`), TEST and P_stop day counts, the P_stop
  mean IC of the analysis rule and the time-forcing outcome (the two fields of the frozen stopping check).
- `SHA256SUMS`.

Sizes: `daily_ic.csv.gz` 2.8 MB (2,806,239 bytes), `daily_ic.parquet` 2.0 MB, `runs.csv` 0.1 MB.

**Is any information missing?** No run failed or was excluded. There are no missing values in `daily_ic`. The
EXT block (2025H1) that the Y2024 bundles also score is not included. Per-stock predictions, selection logs,
per-epoch training curves and model state hashes are in the original `result.json` files and are not released
(the per-run sha256 identifies them).

**Is it a sample?** It is the complete set of runs of the preregistered design (prereg sections 2-4), plus the 27
pilot runs the design reuses.

**Relationships between instances.** Rows of the same (universe, origin, date) share the same cross-section of
stocks and labels; seeds of a model share data and differ only in the random seed; the reference and all networks
share the data bundle. These dependencies are the object of study (H1). Days within a year are autocorrelated
(first-order autocorrelation of model differences about 0.56-0.58).

**Recommended splits.** Use the preregistered tiers: CSI800 2016-2022 confirmatory; CSI300 2016-2021 descriptive;
CSI800 2023 and 2024 and CSI300 2022-2024 are development years (hyperparameters were selected on 2023H2, and the
CSI300 years were seen by the authors before the study). See prereg section 2.

**Errors, noise, redundancy.** IC values are deterministic functions of the trained models and the fixed
references. GPU training on other hardware may not reproduce them bitwise. DUET samples channel masks at inference;
the inference seed is fixed per (model, seed, block) (decision D9), so its values are reproducible on the study
machine but carry that sampling noise.

**Self-contained?** Yes for analysis. Linking back to market data requires rebuilding the provider (docs/DATA.md).

**Confidential, offensive, or personal data?** No. The data describe model performance on public equity indexes;
no person is identified.

## Collection process

**How was the data acquired?** By training the models (`rsi_engine/xmarket/run_formal.sh`, queue
`run_queue.py`, entry `model_job.py`) on data bundles built from a Qlib-format CN provider cut at 2025-06-30 (release 2026-01-06 of the community
dataset github.com/chenditc/investment_data, plus the CSI100 index series; docs/DATA.md), and scoring
each block against the bundle's fixed reference. Each run wrote a `result.json`; `scripts/export_daily_ic.py`
extracted this table from those files.

**Timeframe.** Training 2026-12-07 19:00 to 2026-12-09 11:23 (+0800); pilot runs (CSI300 2022-2024, GRU, MASTER,
CMR-Net) in 2026-11. The underlying market data cover 2010-01-04 to 2024-12-31 for fitting, validation and TEST
blocks; labels never cross a block boundary, so the last TEST labels end within 2024.

**Validation.** Before analysis, `check_runs.py` (stopping rules, time-forcing check) and `analyze --check-only`
(completeness) passed (`rsi_runs/xmarket/formal_001/prechecks/`). The export script refuses runs whose model/seed
disagree with their path or whose dates and values differ in length. For this release, the frozen analysis was
re-run on result files rebuilt from this table; its outputs (`decisions.json`, `known_truth.json`) were
byte-identical to the study's.

**Ethical review.** Not applicable (no human subjects).

## Preprocessing

Values are copied from `result.json` without transformation. Run-level fields are copied or hashed.
`scripts/results_from_daily_ic.py` performs the inverse mapping for the fields the analysis reads.

## Uses

**Used for.** The preregistered analysis (H1-H3 noise structure, three families of model comparisons, known-truth
resampling layer, model confidence set) and the budget-tool calibration (`budget_calibration.py`).

**Other possible uses.** Power and sample-size planning for model comparisons on daily IC; testing alternative
dependence-robust tests or multiple-comparison procedures against a known noise structure; studying seed versus
period variance; teaching.

**Uses to avoid.** The table is not a leaderboard. The preregistered result is that, at this budget, almost no
architecture difference is verifiable (the confirmatory comparison is inconclusive); ranking models by these
numbers repeats the error the study documents. Daily IC is not a trading result and says nothing about
transaction costs or capacity. Development and descriptive years must not be presented as confirmatory evidence.

## Distribution

**How distributed?** With this repository. **When?** With the KDD 2027 Datasets and Benchmarks submission.
**License:** CC BY 4.0 for the derived daily-IC files (`data/LICENSE`). **Third-party restrictions:**
none on the derived statistics as far as the authors know; the underlying market data are not redistributed and
remain under their sources' terms.

## Maintenance

**Maintainer and contact:** TBD by the authors. **Updates:** the table is a fixed record of a completed
preregistered study and will not be changed; errata will be published as new versions with new checksums.
**Extensions:** new runs (other universes, models or years) should be released as separate files with the same
schema and a `source` value naming the study.
