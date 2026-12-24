# V7 复现与结果入口

[研究报告](../reports/v7/研究报告.md) · [结果图](../reports/v7/results.png) · [预设主检验](protocol.md) · [风险探索记录](risk_exploration.md) · [后续验证方案](forward.md)

本轮使用项目本地 Python 3.12.16、原 V4 至 V6 历史缓存和已取回的 Colab 预测。所有路径从项目根目录解释。历史回测截至 2026 年 11 月 27 日，固定 702 个交易日。没有创建自动交易任务。

## 离线核对

```sh
cd csi300-index-enhancement  # repository root
sh v7/reproduce.sh --check
```

默认检查 V5、V6、V7 校验清单、Colab 文件哈希、成交规则、标签成熟日、前缀截断、资金与持仓、29 条回测路径和配对统计量。仅使用本机。命令成功表示存档和数值复核一致。末行 `Statistical verdict: FAIL | Holm < 0.05: 0 of 63` 表示**统计显著性未通过**。

```sh
sh v7/reproduce.sh --summarize
```

该模式在核验输入之后从已存逐日账户重算统计表、归因、稳健性、联合抽样和图，不重训也不重复求解全部交易日。验证日志（未随仓库发布）来自该模式。研究文件校验清单（逐日明细/数据未随仓库发布）锁定脚本、方案、依赖、账户路径、训练日志和原始多重检验判定。可重算的统计表和图另存于 reports/v7。

## 文件与字段

- comparison_daily.csv.gz（逐日明细/数据未随仓库发布） 每行一个交易日。Early、Main、Open5Guard 分别是 V6 早盘、V7 预设主方案和探索候选。net 为日费后收益率，ref 为同窗被动日费后收益率，active 为两者之差，fee 为组合实际费用除以前一日资产，turnover 为双边换手，cash 为收盘现金比例，relative 为累计相对收益。收益率及比例使用小数。各策略完整流水见 runs（逐日流水未随仓库发布）。
- signals7.npz（逐日明细/数据未随仓库发布） 按交易日 date 和证券 codes 对齐。V6 传入前收信号，V7 早盘观测发生在本行日期。候选取 Open5 分数，调用 [risk7.py](risk7.py) 的 Guard 求解，所得实际收盘持仓为 weights_Open5Guard.npz（逐日明细/数据未随仓库发布）。小写 guard 是基础成本情景，大写 Guard 是行业和风格约束版本。
- [primary.csv](../reports/v7/primary.csv) 仅含两项主比较。[all_tests.csv](../reports/v7/all_tests.csv) 汇总 28 项主实验及对照、22 项风险比较、12 项压力及敏感性比较、1 项时段单独对被动检验。[max_stat.csv](../reports/v7/max_stat.csv) 是限于正常资金和费用条件的 12 个策略与两类基准的最大绝对 t 联合抽样。三个文件的校正范围不同。
- [multiplicity.json](../reports/v7/multiplicity.json) 是独立工具对 [tests.json](../reports/v7/tests.json) 的检查结果。本机可用以下命令查看判定，预期退出码为 1。主计算脚本也直接计算 Holm、Bonferroni 和 BH，离线核对不依赖外置工具的安装路径。

```sh
.venv/bin/python "$HOME/.agents/skills/multiple-testing-correction/scripts/multiplicity_gate.py" --tests reports/v7/tests.json
```

## 重建研究过程

全量重建会写入同名输出，复现实验可在独立副本中执行。压缩文件和训练日志可能因时间戳、版本或运算平台变化导致哈希不同。原始校验清单用于验证已存版本。重建后应核对日期、参数、逐日数值与训练审计表。

1. 保留 V4 至 V6 的数据缓存、模拟账户以及 data/raw/baostock_5m 分钟源。按顺序用项目 Python 执行 [base7.py](base7.py)、[morning.py](morning.py)、[labels7.py](labels7.py)。构造前收特征、早盘截面、成交窗口与标签。主训练矩阵共 355,434 行、278 列。早盘观测和成交分开取值，09:40–09:45 留空。成交价格复权因子只用于标签和收益记账。
2. [cloud7.py](cloud7.py) 读取 CSI_SESSION 环境变量指向专用 Colab 会话。用项目 Python 依次执行 `v7/cloud7.py prior`、`panel`、`start`、`status`，日志以 `PASS pred7.npz` 结尾后执行 `fetch` 和 `verify`。上传文件只有 prior7.npz、panel7.npz 和 train7.py。正式拟合前先做小样本测试。原训练使用 8 核 CPU、NumPy 2.4.6、LightGBM 4.6.0、种子 42 和 102，各 180 轮。每年每种规格保存检查点。输入与结果哈希（逐日明细/数据未随仓库发布）及训练日志（未随仓库发布）已取回，本次会话已关闭。
3. 仅重放已取回预测时可从以下顺序开始。除常规路径外，压力回放会再次运行候选并核对全部交易日的持仓、费用、换手和净值。

```sh
py=.venv/bin/python
"$py" v7/combine7.py
"$py" v7/replay.py --smoke
"$py" v7/replay.py
"$py" v7/evaluate.py
"$py" v7/exposure.py
"$py" v7/risk7.py --run
"$py" v7/stress7.py --build --run
"$py" v7/inference7.py
"$py" v7/plot7.py
"$py" v7/check7.py
"$py" v7/audit7.py
```

4. [forward.py](forward.py) 为独立新样本计分器。当前仅通过合成输入和异常输入自测，无未来收益数据。实际使用的时间边界和输入字段见[后续验证方案](forward.md)。
