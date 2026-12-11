# 冻结记录：XMARKET_PREREG_v1（CSI800 确认性，CSI300 描述性）

- 冻结 commit：`927c9729480c16e28abd76d4a133c3a345143bee`（预登记定稿 `rsi_docs/xmarket/XMARKET_PREREG_v1_20261207.md` 的首次提交）
- 冻结时间：2026-12-07 17:53:31 +0800
- 分支：v2，仓库 /data/MASTER_copy（实验机）
- 外部时间戳：OpenTimestamps（2026-12-07 18:57 +0800 提交到 4 个公共日历服务器；2026-12-07 21:47 升级后已锚定到比特币区块 979155）。被时间戳的文件是冻结材料包 `osf_xmarket_freeze.zip`（sha256 `e48efccd7237b7068a6a7e4a7bf7a619449171781add4c9dc881f4a14d8babbb`），证明文件为同目录的 `osf_xmarket_freeze.zip.ots`。验证：`ots verify osf_xmarket_freeze.zip.ots`。
- 原计划的 OSF 登记未完成：OSF API 返回 "Project creation is currently disabled"，随后令牌失效；OSF 上没有创建任何内容。作者于 2026-12-07 改用 OpenTimestamps。

## 冻结文件的 sha256（于冻结 commit）

核验方式：`git show 927c972:<path> | sha256sum`。预登记在之后的 commit 里追加了偏离记录，所以工作区版本的哈希与下表不同，这是预期的。时间戳 zip 只包含定稿、本文件、`analyze.py`、`stats.py`、`origins.py`、`check_runs.py` 与 `bundles.json`；其余冻结文件（`model_job.py`、`run_formal.sh`、`run_queue.py`、`test_stats.py` 以及 `stats.py` 依赖的 `aprime/stats.py`、`specpilot/hac_math.py`、`xarch/exp_a_corrected.py`）通过本文件记录的冻结 commit 哈希间接覆盖。

```
acaa3458a4f0a899b7f7fd31ec1bda085e16e0446bae85f372a270478e0cfd31  rsi_docs/xmarket/XMARKET_PREREG_v1_20261207.md
86d1b2a3654d42c2b46fecffeb74bc12c0ab0f41f2a6614b547882aa355e7150  rsi_engine/xmarket/origins.py
331ec3b19855bc766ee712da5b3516c9b9da8e11e8d1c8ab6579177c4b6b3df3  rsi_engine/xmarket/analyze.py
e60901becd48c0d2e8c158a39bf8adba49d0fbbbcff9c635851d17b419b09b52  rsi_engine/xmarket/stats.py
18113ab0d894bcd551a0393de49df9d51e3f7efd1492f66429d5c19624981261  rsi_engine/xmarket/model_job.py
1b5446e7cec37c10082bbf660a2ddc345c69ac1e8c8de452131e991665599e67  rsi_engine/xmarket/lgbm_rule.py
371457fc637beede79609bccbb38c54d95ca06d7db3207422e5c7e9ddd4d70bb  rsi_engine/xmarket/build_origin.py
1483d9139fe708a642a4079504bcb6b6394eb4ab103ce75973e8b73acbc80636  rsi_engine/xmarket/run_queue.py
519517ea7dcbc8797739aae99cd34cc81b97366eef35382a60baa05cb93adcd8  rsi_engine/xmarket/run_formal.sh
8db2ace7067630771366cc93d50cf223b70b6299b6cc82611ca07987c042afeb  rsi_engine/xmarket/check_runs.py
be54141471c3a2752bfc606599a3028b8d590398a4c87a0f45d37302977933c1  rsi_engine/xmarket/bundle_manifest.py
7f6dd412e9ec66d5adb135c28a767049d4265affcdae703a7c283774944d6fa9  rsi_results/xmarket/freeze/bundles.json
```

预算工具 `budget.py` 不属于冻结的分析（预登记 5.4）。

## 冻结前测试（2026-12-07，默认参数）

```
test_origins: rc=0
test_stats: all checks passed
test_stats: rc=0
test_bundle_manifest: all checks passed
test_bundle_manifest: rc=0
test_check_runs: all checks passed
test_check_runs: rc=0
test_budget: all checks passed
test_budget: rc=0
```
