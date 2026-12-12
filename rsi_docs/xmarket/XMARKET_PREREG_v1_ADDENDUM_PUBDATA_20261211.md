# 补充预登记：公开数据来源复现（XMARKET_PREREG_v1 附录 P，定稿）

状态：**定稿**（作者 2026-12-11 确认）。本文件首次提交的 commit（`pubdata` 分支）即为本补充的冻结点，随后用 OpenTimestamps 对冻结材料包打时间戳，记录于 `rsi_results/xmarket/pubdata_001/FREEZE.md`。**冻结之前不建任何新数据包，也不做任何训练（包括第 4 节的探测运行）。**

与主预登记的关系：主预登记（`XMARKET_PREREG_v1_20261207.md`，冻结 commit `927c972`）的确认性结果已于 2026-12-09 产生，本补充**不改变、不替代**这些结果。本补充是一项次要研究，问题只有一个：只用无需账号的公开数据重建全部输入后，冻结的分析会不会得到同样的结论。论文中作为"数据来源复现"单独报告。

## 1. 背景（冻结前已知的事实）

- 主研究的原始数据与 `github.com/chenditc/investment_data` 的 2026-01-06 版（`qlib_bin.tar.gz`，492,828,671 字节，sha256 `556f9da869f01184bd44a1d3f8f9ff8bbdb3b031f8b8fccaaa6b120803ac50e4`，Apache-2.0）全部 60,168 个文件逐字节一致（2026-12-11 核对）。
- 唯一不来自公开版本的输入是 CSI100 指数（000903，Qlib 代码 sh000903），研究时取自 Tushare Pro。中证指数公司官网公开接口的同一序列，与研究所用版本相比（2026-12-11 实测，4,004 个交易日）：成交量与复权因子逐字节一致；开高低收最大差 0.0054 点；成交额最大相对差 3.7×10⁻⁵。
- 因此本复现中**数据的唯一变化**是 sh000903 的五个字段（open、high、low、close、amount）的舍入差。

## 2. 数据（冻结时写死）

1. 源数据：investment_data 2026-01-06 版，按上面的 sha256 校验；用冻结的 `rsi_engine/seal/build_dev_provider.py` 在 2025-06-30 截断。预期截断结果与主研究的 `cn_data_dev_20250630` 逐文件相同（`provider_v3_MANIFEST` 的哈希），不同即停止并报告。
2. CSI100：使用 2026-12-11 已取得的官网数据存档（`/data/rsi_export/csindex_fetch_20261211`，`fetch_manifest.json` 的 sha256 为 `75c1ca01992d3b0305795a1a9f88e3eb64cd700d7b910700ce748831599417dd`），用 `rsi_engine/xmarket/fetch_csi100_csindex.py patch`（与公开仓库 `scripts/` 中的同名脚本逐字节相同）加入，得到新提供方 `provider_pub`。**不重新抓取**，避免官网日后修订造成差异。
3. 将 `provider_pub` 与主研究的 `provider_v3` 逐文件比较（`diff -rq`）：预期只有 sh000903 的五个数值文件（open、high、low、close、amount）以及两个记录来源路径的清单文件（`MANIFEST.json`、`index_supplement_manifest.json`）不同。出现任何其他差异即停止并报告。
4. 18 个数据包：用冻结的构建脚本（`rsi_engine/xmarket/build_origin.py`；CSI300 Y2022–Y2024 用 `rsi_engine/aprime/build_origin.py`）从 `provider_pub` 构建，写入新位置，不覆盖主研究的数据包。逐文件哈希另存为 `bundles_pub.json`，并与主研究的 `bundles.json` 对比、报告哪些文件不同（预期只有包含市场特征的文件不同）。

## 3. 代码

- 训练、选模、评分、分析代码与主研究冻结版本完全相同，主研究的全部测试原样通过。
- 唯一的代码改动在独立的 `pubdata` 分支上：`rsi_engine/xmarket/origins.py` 中两个常量，`BUNDLES` 改为 `/data/rsi_export/xmarket_pub`、`PILOT_BUNDLES` 改为 `/data/rsi_export/aprime_pub`。复用规则 `reused()` 不变，分析输入沿用主研究的两目录布局，因此冻结的 `analyze.py` 无需任何改动。
- 新增脚本（不属于主研究的冻结分析）：`run_pubdata.sh`（按顺序执行第 2、4、5、6 节；训练任务的环境变量与 `run_queue.py` 完全相同）、`probe_compare.py`（第 4 节判定）、`assemble_runs.py`（第 5 节组装）、`compare_pubdata.py`（第 6 节判据）、`fetch_csi100_csindex.py`，以及测试 `test_pubdata.py`。

## 4. 探测：哪些模型受数据变化影响

- 对 10 个模型臂（`lgbm`、`lgbm_lr005`、`lgbm_pilot`、`gru`、`master`、`cmrnet`、`timemixer`、`itransformer`、`duet`、`lift`），各在两个格子上用种子 0 训练一次：CSI800 Y2016（xmarket 构建的数据包）与 CSI300 Y2022（aprime 构建的数据包），共 20 次。
- **判定规则（写死）**：一个模型臂在两个格子上都满足以下全部条件，判为"不受影响"：
  1. 选中的模型状态哈希与主研究同一格子、同一种子的运行完全相同（MASTER 两条选模规则各自比较）；LightGBM 比较 `state_sha256`；
  2. P_stop 的逐日 IC 序列逐位相同；
  3. 时间强制检验通过。
  任一条件在任一格子不满足，判为"受影响"。
- 探测只读取状态哈希、P_stop 逐日 IC 和时间强制检验，**不读取任何 TEST 分数**（读取方式同 `check_runs.py`）。
- 依据：数据变化只发生在 sh000903；在固定种子和逐位确定的训练下，若模型不使用受影响的输入，训练轨迹与选中状态必然逐位相同。主研究已核对同种子逐位复现（预登记第 0 节）。

## 5. 正式重跑与组装

- 受影响的模型臂：两个股票池 × 9 个起点 × 3 个种子全部重训，输出 `rsi_runs/xmarket/pubdata_001`。主研究训练过的格子用冻结的 `run_formal.sh`；主研究复用小试的格子（CSI300 Y2022–Y2024 的 GRU、MASTER、CMR-Net）直接调用 `model_job`，环境与 `run_queue.py` 相同。失败重跑一次、两次失败的处理、第 9 节停止条件，均与主研究相同。
- 不受影响的模型臂：不重训，分析时直接使用主研究的运行（包括复用的小试运行）。
- `assemble_runs.py` 生成与主研究布局相同的两棵符号链接目录（主研究训练的格子、复用小试的格子各一棵）：受影响模型指向 `pubdata_001`，其余指向主研究原运行；分析以 `--runs <组装>/formal --pilot-runs <组装>/pilot` 运行。

## 6. 分析与复现判据

- 在组装后的运行上，用冻结的 `analyze.py` **只运行一次**，输出 `rsi_results/xmarket/pubdata_001`。三层年份、各族、已知真值层、D7 判定全部照主研究。
- 复现判据（事先写死，描述性，不做显著性检验）：
  - **P1**：D7 情形与主研究相同（主研究为 B）。
  - **P2**：CSI800 上 H1、H2、H3 的判定逐条与主研究相同。
  - **P3**：CSI800 第一族点估计的变化绝对值 ≤ 0.001 IC，且判定状态相同。
  - **P4**（报告，不判定）：第二族 7 项与第三族各项的点估计变化与判定变化；受影响模型每次运行的 TEST 逐日 IC 与主研究对应运行的相关系数和平均绝对差；CSI300 描述层的同一套比较。
- P1–P3 全部满足，记为"公开数据复现成立"；否则逐条报告不一致之处，主研究的确认性结论不因此改写，论文中如实报告差异。

## 7. 停止条件

- 第 2 节第 1、3 步出现预期之外的文件差异：停止，报告，由作者决定。
- 探测中任一模型臂的时间强制检验失败：停止，由作者决定。
- 正式重跑沿用主研究第 9 节（`check_runs.py`）。

## 8. 资源与时间（估计）

- 数据：截断约 10 分钟；18 个数据包约 2 小时（CPU）。
- 探测：20 次，8 张卡约 2–3 小时。
- 正式重跑：若仅 MASTER 受影响，54 次约 6 小时；若更多模型受影响，按主研究的单次耗时相应增加，最多约 40 小时。
- 分析：约 10 分钟。

## 9. 冻结清单

本定稿；`pubdata` 分支上的 `origins.py`；第 3 节列出的新增脚本与测试；investment_data 版本 sha256（第 1 节）；CSI100 官网存档 `fetch_manifest.json` 的 sha256（第 2 节）。各文件的 sha256 与冻结前测试结果记录在 `rsi_results/xmarket/pubdata_001/FREEZE.md`。

## 偏离记录

（冻结后填写）
