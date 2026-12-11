# Data: sources, reconstruction and redistribution boundary

ICVerify introduces one derived dataset (daily rank IC per run, `data/daily_ic/`, described in `DATASHEET.md`). It
does not redistribute market data. This document explains where the market data came from, how to rebuild the
Qlib provider and the 18 data bundles the models were trained on, and how to check a rebuild against the
checksums recorded during the study.

## 1. Lineage of the study's provider

```
chenditc/investment_data release 2026-01-06, qlib_bin.tar.gz  (sha256 556f9da869f01184bd44a1d3f8f9ff8bbdb3b031f8b8fccaaa6b120803ac50e4;
  the community Qlib-format CN dataset that Qlib's documentation points to while its official dataset is disabled;
  Apache-2.0; unpacked to ~/.qlib/qlib_data/cn_data on the study machine; all 60,168 files byte-identical)
  calendar 2005-01-04 .. 2026-01-06, 5,103 days, 6,016 instrument directories
  calendars/day.txt sha256 43741d7d10540daaf4307de6fedbdf90ce2162381f53eb76e8814f221a9b999b
        |
        |  rsi_engine/seal/build_dev_provider.py --cutoff 2025-06-30   (builder sha256 2b096f4b…, recorded in MANIFEST.json)
        v  drops every calendar day, instrument interval and feature value after 2025-06-30
cn_data_dev_20250630   (57,068 files; per-file sha256 in data/provider_checksums/provider_v3_MANIFEST.json.gz)
        |
        |  rsi_engine/specpilot/complete_market_index.py fetch + patch   (script sha256 46960b80…)
        v  adds the CSI100 index sh000903 (7 fields, 4,004 rows, 2009-01-05 .. 2025-06-30) from Tushare Pro index_daily;
           the base files are copied unmodified (base_files_verified 57,069)
provider_v3            (the provider of the study; calendar 2005-01-04 .. 2025-06-30, 4,975 days, 5,707 instruments)
        |
        |  rsi_engine/aprime/build_origin.py  (CSI300 Y2022-Y2024 = pilot origins T1-T3)
        |  rsi_engine/xmarket/build_origin.py (the other 15 cells)
        v
18 data bundles        (per-file sha256 in rsi_results/xmarket/freeze/bundles.json, part of the freeze)
```

The three market indexes used as market features are `sh000300` (CSI300), `sh000903` (CSI100) and `sh000905`
(CSI500) (`qlib_ext/MASTERTSDatasetH_close.py`, `MARKET_INDEXES`). The Qlib CN bundle on the study machine had no
usable `sh000903` series, hence the supplement. The study fetched it from Tushare Pro; for reconstruction this
release uses the index publisher's public endpoint instead (section 2, step 3), which needs no account.

### Checksums recorded for others to compare (read-only, on the study machine, 2026-12-11)

Study provider `provider_v3`:

| file | sha256 |
|---|---|
| calendars/day.txt (= day_future.txt) | `8bffaf23ad01633b8dc90259d5e6ea85bd26294c78cc64307f75f0e9a8018dd3` |
| instruments/all.txt | `6a3ffcfdc2355e0fb289b21583571063c682bb9f1385bd3a73308dc864bc35d0` |
| instruments/csi300.txt | `71bf0223aa5190c594f4fb2dd293d0a0690af63f3b2d04c5d8f40eecbef36731` |
| instruments/csi500.txt | `e4786c4c314c0c0b9b67aa84a85eb1effe6f24bacb54257c9689d96e96149fa7` |
| instruments/csi800.txt | `a97fc9dd1fbb8f6f465ccf20561f00b601143860ae319e51b8e950eef276b458` |
| instruments/csi1000.txt | `b7d94fc9de9a7f94fb062253739fb9c18e6846431b3d33963819187e31308299` |
| instruments/csiall.txt | `a39eeaf4686090c493fbbd938a81c8194456f19197fd95430f411d973d974402` |
| MANIFEST.json (as shipped, gzip-decompressed) | `46f5bd63cffd66fcfb271265040238227ef34899475908cd9f41ecf99812298a` |
| index_supplement_manifest.json | `4bccbd60813ef02f6f3ac4f451c71c4f2f9148631de529e84a2e203317820da9` |

Source bundle (`cn_data`, before the cut) = investment_data release 2026-01-06 (checked file by file on 2026-12-11):

| file | sha256 |
|---|---|
| calendars/day.txt (ends 2026-01-06) | `43741d7d10540daaf4307de6fedbdf90ce2162381f53eb76e8814f221a9b999b` |
| calendars/day_future.txt | `8994934b74929ce739c8860c6a80da4b6970632cb607f604171970ca51e5a3e1` |
| instruments/all.txt | `c316cbd3d1af28061ab767429d2af25a608ed6e4247d6a00dc6ab7b5661e155a` |
| instruments/csi300.txt | `468616c740258cc4f4f1a05b260b89fcf6a48d634e9811041236495faae93113` |
| instruments/csi500.txt | `2cd2e666842317580068bf839f1d457312d91eecc3c0f71bff7635350ba072b0` |
| instruments/csi800.txt | `0e7e56d04a0178fb557496d7bbcfe2229d588f21f5bce4c82dcdfdfcdff4105d` |
| instruments/csi1000.txt | `3c4d1d7056c3c2749ceb1beb5e1d5663c0e1532698f281560ac7ab319443bcfa` |
| instruments/csiall.txt | `58257b4b434a24a50884ef2148dd0c448d03cb8dc668bec164e895ae62951cba` |

`data/provider_checksums/provider_v3_MANIFEST.json.gz` holds the sha256 of every calendar, instrument and feature
file of the 2025-06-30 provider (file names and hashes only, no values); `provider_v3_index_supplement_manifest.json`
records the Tushare fetch (row count, dates, unit conversion, hashes of the seven written files). The `source` and
`base_provider` fields in these two files are absolute paths on the study machine; they are kept as recorded.

## 2. Rebuilding

`scripts/rebuild_data.sh` runs the steps below; each step can be run alone. Run `scripts/setup_paths.sh` first if
you want to build bundles (the builders write to hard-coded `/data/rsi_export/...` paths).

1. **Source data.** Download release 2026-01-06 of `github.com/chenditc/investment_data`
   (`https://github.com/chenditc/investment_data/releases/download/2026-01-06/qlib_bin.tar.gz`, 492,828,671 bytes,
   sha256 `556f9da869f01184bd44a1d3f8f9ff8bbdb3b031f8b8fccaaa6b120803ac50e4`) and unpack it with `--strip-components=1`. Qlib's documentation
   currently points to this community dataset because Qlib's official dataset is disabled. On 2026-12-11 every one of
   its 60,168 files was byte-identical to the study's `cn_data`. Releases are published daily; use this tag, not
   `latest`. `rebuild_data.sh download` does this and checks the sha256.
2. **Cut at 2025-06-30.** `python rsi_engine/seal/build_dev_provider.py --source <cn_data> --out <dev> --cutoff 2025-06-30`.
3. **CSI100 index (public, no account).** `python scripts/fetch_csi100_csindex.py fetch --base-provider <dev> --out <fetch>`
   and `python scripts/fetch_csi100_csindex.py patch --base-provider <dev> --fetched <fetch> --out <provider_v3>`. The
   script reads the China Securities Index endpoint
   `https://www.csindex.com.cn/csindex-home/perf/index-perf?indexCode=000903&startDate=...&endDate=...` (the index is
   now named CSI A100; same code and history), keeps the provider's trading days (the endpoint also returns some
   holidays, with null values), overlaps its yearly windows because a window ending on 31 December can omit that day,
   and converts turnover from 100-million CNY to CNY. Measured against the study's Tushare-based files on all 4,004
   trading days (2009-01-05 .. 2025-06-30, fetched 2026-12-11): volume and factor are byte-identical; open, high,
   low and close differ by at most 0.0054 index points (CSIndex rounds to two decimals); amount differs by at most a
   relative 3.7e-05 (two-decimal rounding of 100-million CNY). `data/provider_checksums/csindex_sh000903_expected.json`
   records these numbers and the sha256 a public rebuild should reproduce. The study's original route is kept as
   `rebuild_data.sh index_tushare` (Tushare Pro token, read from the environment only).

4. **Check the provider.** `python scripts/check_provider.py --provider <provider_v3> --report diff.json` compares
   every file with the study's checksums and prints equal/different/missing counts per field; for the seven
   `sh000903` files it also accepts the public CSIndex rebuild hashes and reports how many files matched those.
5. **Check the recipes.** `python scripts/check_parent_recipes.py --provider <provider_v3>` derives every bundle's
   `parent_recipe.json` from `configs/e3_struct_v3_parent_recipe.json` and the calendar and compares it with the
   freeze. On the study's provider all 18 match.
6. **Build the bundles.** `python -m rsi_engine.aprime.build_origin --origin T1 --out /data/rsi_export/aprime/T1 --provider <provider_v3>`
   (and T2, T3), then `python -m rsi_engine.xmarket.build_origin --universe csi800 --origin Y2016 --provider <provider_v3>`
   for each of the 15 other cells. CPU only; each builder checks that every inference cross-section equals the
   Qlib handler output bit for bit and refuses a provider that extends past 2025-06-30.
7. **Check the bundles.** `python scripts/check_bundles.py --bundles <dir>` compares every file with
   `rsi_results/xmarket/freeze/bundles.json`. `blocks.json` and `build_manifest.json` embed absolute paths (dataset
   module path, provider path) and match only at the original locations; samplers, scoring references, fitted
   processors, recipes and provider snapshots depend only on data and code. Each bundle's `provider_snapshot.json`
   pins the raw bytes of the CSI300 constituents' features and the three index series over the bundle's date range,
   so a bundle-level mismatch can be traced to provider files.

## 3. Why byte-identical reconstruction may fail

- **Pinned release.** The base data are byte-identical to a fixed public release (step 1). If that release were
  withdrawn, a later release would differ (history revisions, adjustment factors, constituents).
- **CSI100 from a public source.** The public CSIndex series agrees with the study's Tushare copy only to rounding
  (step 3), so a provider rebuilt from public sources differs from the study's in five `sh000903` files, and every
  bundle whose market features read that series differs accordingly. The differences are at the 1e-6 relative level.
  The study's Tushare fetch archive is not redistributed.
- **What to do with a non-identical rebuild.** `check_provider.py` and `check_bundles.py` localise the
  differences. A rebuild with differences supports a methodological rerun of the study, not an exact numerical
  replication; the released daily IC (`data/daily_ic/`) is the exact record of what was observed and is sufficient
  to rerun the frozen analysis (README, step 2).

## 4. Redistribution boundary

Released: the derived daily rank IC per run and day; per-run metadata (hashes, selected epoch, training seconds,
P_stop mean IC, time-forcing outcome); per-file sha256 of the provider; bundle manifests (hashes); code.

Not released: raw or adjusted prices, volumes, index series, constituent lists, Alpha158 features, labels, data
bundles (samplers), per-stock predictions, trained weights, and the Tushare fetch archive. Prices and constituent
histories remain under the terms of their sources (chenditc/investment_data, Apache-2.0; China Securities Index;
Tushare for the study's original CSI100 copy). The
daily IC is a single cross-sectional rank statistic per day and run; it does not allow prices or per-stock values
to be reconstructed.
