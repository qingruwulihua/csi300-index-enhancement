# V6 复现与数据入口

[研究报告](../reports/v6/研究报告.md) · [主比较约定](protocol.md) · [结果图](../reports/v6/results.png) · 核验日志（未随仓库发布）

## 离线复现

在已有工作区使用 Python 3.12.16 环境和原 V4、V5 缓存。核验包含输入和代码校验、模拟成交自测、截断与未来值扰动、配对统计重算、主组合及候选逐日核对和绘图。仅更新衍生诊断和图表，不会启动 Colab。

```bash
cd csi300-index-enhancement  # repository root
sh v6/reproduce.sh --check
```

输出最后一行应为 `PASS: V6 historical research workflow`。如需从已归档的年度预测重新生成信号和全部 31 条新增历史路径，可以在同一目录运行下列命令。该模式重新写入 V6 的信号、持仓、成交表和统计文件，保留旧版本。

```bash
sh v6/reproduce.sh --rebuild
```

离线回放使用现有 NumPy 2.5.5、pandas 3.1.1、SciPy 1.18.1、Clarabel 0.11.1 与 Matplotlib 3.11.2。图表优先使用 macOS 华文黑体。归档的 33 项研究快照（逐日明细/数据未随仓库发布） 与 5 项云端文件校验（逐日明细/数据未随仓库发布） 对应本次代码和输入。修改算法以后应在独立实验目录创建相应版本的快照。

## 文件对应关系

| 数据或结果 | 读取方式 |
|---|---|
| 原始逐年预测（未随仓库发布） | pred 列顺序见 names。date 和 stock 与 V5 面板对齐。audit 包含年份、任务号、训练行数、标签最晚成熟日、预测首日和预测行数 |
| 每日信号（未随仓库发布） | 按 dates × codes 排列。Night 是隔夜选股分数，Joint 和 NightOnly 是传给组合优化器的信号，两者都含 V5 基础项。Tilt 后缀只记录新增分量。无信号处为 NaN |
| 主方案持仓（未随仓库发布） | date 为成交日，codes 为股票，weights 为收盘权重。现金见逐日记录 |
| 早盘候选持仓（未随仓库发布） 与 尾盘候选持仓（未随仓库发布） | 相同的隔夜增量和自适应成本规则，成交窗口不同 |
| [主检验](../reports/v6/primary.csv) | 第一行是 RankIC 差，第二行是年化净收益差。收益以小数表示，乘 100 转成百分点 |
| 主方案与对照（逐日明细/数据未随仓库发布） | signal 为信号日，date 为成交日。active 为相对同口径被动日收益差，delta_v5 为相对 V5 的日净收益差 |
| 候选逐日记录（逐日明细/数据未随仓库发布） | window 的 open、late 分别对应早盘和尾盘。case 的 guard、cost5、large 分别为 1,000 万元、额外费用 5 bp、1 亿元 |
| [分年预测](../reports/v6/alpha_year.csv) 与 [稳健性检验](../reports/v6/robust_ic.csv) | night3、night1 指可持有的三段、单段隔夜收益，day3 指三段日内收益，total 指三日开盘到开盘总收益。Split 按评价标签采用 V5 对应分量 |
| [主方案统计](../reports/v6/portfolio.csv) 与 [同信号窗口比较](../reports/v6/candidate_stress.csv) | V5 为原交易信号，Joint 为联合信号。dynamic 后缀表示按流动性调整交易成本。未带该后缀时沿用 V5 固定门槛 |

## 训练和验证过程

1. [night_features.py](night_features.py) 从本地 V4 行情与 V5 的分钟特征、历史行业生成新增 39 列。截断到 2025 年末复算前 290,398 行并逐项比较。运行 [build.py](build.py) 产生 b6.npz 和 x6.npz。基础输入与新增列按日期独立编码为 1 至 254 档，0 代表缺失。没有把完整原始行情文件传给训练任务。
2. 本次 Colab 高内存 CPU 有 8 个逻辑核，使用 NumPy 2.4.6、LightGBM 4.6.0。对 4 个年度、4 个目标或特征规格和两个种子进行 32 次拟合。每个年度规格完成后保存两种子的平均预测与输入指纹。每棵树最多 15 个叶节点，正式训练 180 轮。复现训练需使用独立副本，先在已有新会话中设置 CSI_SESSION，再按顺序执行 `v6/remote6.py upload`、`start`、`status` 和 `fetch`，均用项目 Python 调用。start 先做小样本测试。status 显示 `PASS pred6.npz` 后才能取回。取回后核实哈希并关闭该任务的会话。现有 训练日志（未随仓库发布） 和预测已保存。
3. [signals6.py](signals6.py) 在本机用 2023 年起的逐年预测估计滚动增量。[friction.py](friction.py) 按买卖分别计算交易成本。[portfolio6.py](portfolio6.py) 沿用 V5 的实际成交、换股和风险模型，先核对原版三个情景各 12 天的完整记录，再运行 10 条新路径。V5 9 条对照直接从原文件读取。
4. [timing.py](timing.py) 复用 V5 的分钟线校验逻辑。首次重建下午窗口时运行 `.venv/bin/python v6/timing.py --build --run`，需要本地 422 只股票的分钟文件。常规离线回放直接读取已归档的 afternoon.npz。时点研究新增 11 条路径，另由 [timing_stress.py](timing_stress.py) 和 [candidates.py](candidates.py) 增加 8 条尾盘及 2 条早盘压力路径。两条候选在补存持仓时整段重放并核对。
5. [study.py](study.py)、[robust.py](robust.py) 和 [check.py](check.py) 分别生成配对统计、稳健性与核验记录。历史日历固定到 2026-11-27。该版本没有接入真实交易，也没有把之后的新交易日计入指标。
