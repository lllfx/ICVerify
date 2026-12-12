# 公开数据来源复现结果（补充预登记 P）

- 冻结：`pubdata` 分支 commit `7b58500`（2026-12-11），OpenTimestamps 锚定比特币区块 979697（`FREEZE.md`、`pubdata_freeze.zip.ots`）。
- 主研究冻结 commit `927c972` 与其确认性结果不变。

## 1. 数据（第 2 节）

- investment_data 2026-01-06 版 sha256 校验通过；截断后的提供方与主研究逐文件比较，只有预期的 7 个文件不同：sh000903 的 open、high、low、close、amount，以及记录来源路径的 `MANIFEST.json`、`index_supplement_manifest.json`（`provider_diff.txt`）。
- 18 个数据包：每个数据包只有含市场特征的文件不同（三个样本文件、`processors.pkl`、`provider_snapshot.json`、`build_manifest.json`；两个 Y2024 数据包另有 EXT 样本），评分用的 `P_stop_reference.json`、`TEST_reference.json` 在 18 个数据包中全部相同（`bundles_diff.json`）。抽查 CSI300 与 CSI800 的 Y2016 TEST 样本：Alpha158 的 158 列与最后两列 0 个数值不同，63 列市场特征最大差 0.0013。

## 2. 探测（第 4 节）

只有 MASTER 受影响：两个探测格子上状态哈希与 P_stop 逐日 IC 均不同。其余 9 个模型臂（`lgbm`、`lgbm_lr005`、`lgbm_pilot`、`gru`、`cmrnet`、`timemixer`、`itransformer`、`duet`、`lift`）在两个格子上状态哈希相同、P_stop 逐日 IC 逐位相同，按规则沿用主研究运行。时间强制检验全部通过（`probe_result.json`）。执行说明：GPU 0–2 被其他容器的任务占用，探测与重跑只用 GPU 3–7；首次启动的探测在发现占用后立即停止并删除，整体重跑。

## 3. 重跑与分析（第 5、6 节）

- MASTER 54 次（2026-12-12 01:50–10:58），无失败、无重跑、无排除；停止条件检查与完整性检查通过。
- 冻结的 `analyze.py` 在组装后的 540 个运行上只运行一次（`analysis/`）。

## 4. 复现判据

| 判据 | 主研究 | 公开数据 | 结果 |
|---|---|---|---|
| P1 D7 情形 | B | B | ✓ |
| P2 CSI800 H1 / H2 / H3 | 成立 / 成立 / 成立 | 成立 / 成立 / 成立 | ✓ |
| P3 第一族 CSI800 | +0.0036400，无法判断 | +0.0036423，无法判断（变化 +2.3×10⁻⁶） | ✓ |

**公开数据复现成立。** P4（报告）：第二族 7 项与第三族 21 对在两个层次上判定全部不变；MASTER − LightGBM 的点估计 CSI800 +0.0028 → +0.0028，CSI300 +0.0006 → +0.0007。54 次 MASTER 重跑与原运行的 TEST 逐日 IC 相关系数中位数 1.000（最小 0.999），平均绝对差中位数 CSI800 0.0011、CSI300 0.0020（`compare.json`）。
