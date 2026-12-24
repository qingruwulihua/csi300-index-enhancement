# V5 复现说明

[研究报告](../reports/v5/研究报告.md) · [结果图](../reports/v5/results.png) · [实验前约定](protocol.md) · 离线核验日志（未随仓库发布）

## 现有工作区

项目根目录有现成的 Python 3.12.16 环境。离线回放使用 NumPy 2.5.5、pandas 3.1.1、SciPy 1.18.1、Clarabel 0.11.1 和 Matplotlib 3.11.2。绘图默认使用 macOS 华文黑体。当前结果固定到 2026-11-27，脚本对交易日数、日期和文件做严格校验。

```bash
cd csi300-index-enhancement  # repository root
sh v5/reproduce.sh --check
```

这条命令校验 14 个云端相关文件、执行规则、已存路径、样本截断和未来值扰动，重算诊断表，导出候选信号与逐日比较，重画结果图。正常结束会打印 `PASS: V5 offline workflow`。检查不分配云端会话。

若需要从已保存的逐年预测重建全部研究结果，执行下列命令。它会重写 V5 的衍生分数、持仓、回放日志表和图，不修改旧版代码或原始预测。

```bash
sh v5/reproduce.sh --rebuild
```

重建按顺序执行 signals、simulation、review、overlay、audit_overlay、lot_check、stress 及核验脚本。30 条原定路径，9 条新增叠加路径，11 条取整调整路径，共 50 条不同回放。另存一条复用的 RV5 对照。主样本内只使用训练前写明的两项主检验。后两个阶段均属于观察历史结果后的探索。

## 结果入口

| 文件 | 内容 |
|---|---|
| [primary.csv](../reports/v5/primary.csv) | Split 与 Control 的预设预测和组合比较。第一行单位为 RankIC，第二行是年化收益差的小数 |
| [alpha.csv](../reports/v5/alpha.csv) | 样本平均 RankIC、前 30 名相对横截面均值的收益和斜率。后两项以 bp 计 |
| [guard_stress.csv](../reports/v5/guard_stress.csv) | guard 为研究候选，plain 关闭额外交易门槛，cost5 实扣额外 5 bp，large 为 1 亿元 |
| [guard_tests.csv](../reports/v5/guard_tests.csv) | 取整调整后同组 10 项配对检验及多重校正。delta 用小数记录，乘 100 得百分点 |
| candidate_daily.csv.gz（逐日明细/数据未随仓库发布） | 信号日、交易日、被动、低波、候选的净收益、净值、现金、双边换手、费用和实际风险偏离。active 和 increment 为当日收益差 |
| candidate_signals.npz（未随仓库发布） | dates、codes 与信号日 × 股票矩阵。increment 为原始 Split 减 Control，SlowOverlay 为 RV5 加增量再平滑，SlowRV 为平滑对照，缺失处为 NaN。分数用于排序和优化 |
| guard_SlowOverlay.npz（未随仓库发布） | date 为实际成交日，codes 为股票列，weights 为当日收盘持仓权重。现金另见逐日对照表 |
| 校验清单（逐日明细/数据未随仓库发布） | 代码、非衍生输入与云端校验表的快照。可在项目根目录运行 `shasum -a 256 -c reports/v5/research.sha256` |

## 数据与训练

- 先复用 [V4](../v4/README.md) 的 market、panel、daily、raw、fac、trees、scores 以及权重代理与行业缓存。V5 的 execution 依赖本地 Qlib 与 BaoStock 五分钟数据。组合使用原风险估计器和更新到信号日收盘的权重代理。
- 在单独的工作副本里从原始输入重新生成数据时，先用 `v5/industry.py` 补齐缺少的 8 个季度行业快照。缓存齐全时可跳过。依次用项目 Python 运行 `v5/panel.py`、`v5/features.py` 与 `v5/execution.py --self-test --build --check`。切分 2023 年暖启动数据的代码如下。

```python
import numpy as np
with np.load("data/v4/daily.npz") as a:
    keep = a["date"] < 20240101
    np.savez_compressed("data/v5/daily23.npz", **{k: a[k][keep] for k in a.files})
```

- 本轮在 Colab L4 会话完成训练。CPU 运行早期日频补预测和四个 LightGBM 任务，GPU 运行 CNN-TCN。未重训 V4 已有预测。三个输入文件为 daily23.npz、feat5.npz、panel5.npz。脚本 early.py、tree5.py、network.py 均先用 `--smoke` 再正式训练，工作目录为这三个文件所在目录。输出分别是 fill23.npz、tree5.npz、net5.npz。训练日志分别见 日频（未随仓库发布）、树模型（未随仓库发布）、网络（未随仓库发布）及续跑（未随仓库发布）。
- 2023 年两个网络种子使用确定性 cuDNN 完成。随后用 resume.py 校验训练指纹，复用 2023 年两份检查点，2024–2026 年使用默认 cuDNN 内核。重新训练时，在全新云端目录先执行 `python -c "import network as n; n.YEARS=(2023,); n.main()"`，再执行 `python resume.py`。默认内核可能出现数值差异。逐次重训的校验表与原实验分开保存。
- cloud.py 提供已分配 Colab CLI 会话的数据传输与状态查询。使用环境变量 CSI_SESSION 指定会话，仅发送上述必要文件和训练代码。retrieve.py 默认检查本地文件，`--fetch` 用于取回网络结果和日志并写入云端哈希。当前实验已取回、校验并关闭会话。
- 保存的原始预测是此次离线回放的起点。若扩充历史，需同步更新动态成分、五分钟窗口、公司行为、指数权重代理、滚动训练年和固定日历检查。在新的未观察区间另存结果，保留本次文件用于核对。当前代码只进行历史模拟，不接交易账户。
