# 事后检查：MASTER 在 CSI800 上使用原论文门控温度（β = 2）

日期：2026-12-12。性质：**事后（post hoc）**，不是预登记的确认性分析，不改变主研究（冻结 commit `927c972`）的任何结论。起因：投稿前审稿指出，主研究中 MASTER 在两个股票池都使用作者代码的 CSI300 设置（β = 5），而 MASTER 原论文在 CSI800 上使用 β = 2；与此同时作者自己的 CMR-Net 使用按股票池定制的结构，可能被认为不对称。本计划在任何训练之前写定并提交。

## 设计

- 分支 `master_beta2`（从 `kdd27-xmarket` 分出）。唯一的代码改动：`rsi_engine/xarch/master_job.py` 中 β 读取环境变量 `MASTER_BETA`，默认 5（不设置时与主研究完全相同；测试 `test_master_beta.py`）。
- 训练：仅 CSI800 的 MASTER，9 个起点 × 3 个种子 = 27 次，`MASTER_BETA=2`，使用主研究自己的数据包（`/data/rsi_export/xmarket/csi800`），冻结的 `run_formal.sh`（`MODELS=master`，输出 `rsi_runs/xmarket/master_beta2_001`）。GPU 1、2 被其他用户占用，使用 GPU 0、3–7。CSI300 不变（原论文在 CSI300 上即为 β = 5）。
- 运行后核对：每个运行的日志中 MASTER 配置行显示 `'beta': 2`。
- 分析：`posthoc_master_beta2.py assemble` 生成与主研究布局相同的链接树（CSI800 的 MASTER 指向新运行，其余全部指向主研究运行），在其上运行冻结的 `analyze.py` 一次，输出 `rsi_results/xmarket/master_beta2_001`；`report` 并列给出 CSI800 上 MASTER − LightGBM（第二族）、第一族与 H1–H3 判定在 β = 5（主研究）与 β = 2 下的结果。

## 报告方式（无论结果如何）

论文中以一句话加附录一行报告：β = 2 下 CSI800 的 MASTER − LightGBM 点估计、95% 区间与 Holm 判定，以及第一族与 D7 情形是否改变；明确标注为事后检查。主研究的确认性结论以冻结分析为准，不因本检查改写。
