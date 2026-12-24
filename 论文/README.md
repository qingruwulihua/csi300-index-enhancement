# 开盘量价信息与沪深 300 指数增强

[阅读论文](开盘量价信息与沪深300指数增强.pdf) · [编辑正文](源码/main.tex) · [完整研究演进](../docs/研究演进.md) · [原实验报告](../reports/v7/研究报告.md)

本文是一份研究工作论文。账户评价期为 2024 年 1 月 3 日至 2026 年 11 月 27 日。第 7–8 页区分预设主方案与事后筛选的五日组合，第 10–11 页讨论成交归因，第 12 页列出成本和资金情景。第 13 页的文献标题可以点击。

## 读数和原始依据

| 论文内容 | 输入与生成方式 |
|---|---|
| 动态成分及价格核对 | 清洗汇总（逐日明细/数据未随仓库发布）、逐股票日质检、[权重说明](../v4/weights.md) |
| 表 1、表 2 的训练与预测 | [V7 训练代码](../v7/train7.py)、训练记录（未随仓库发布）、[RankIC](../reports/v7/ic.csv)、[配对检验](../reports/v7/ic_tests.csv) |
| 第 6 页三夜收益的独立对照 | [V6 分数](../reports/v6/alpha.csv) 与 [V6 消融检验](../reports/v6/alpha_tests.csv) 中的 night3、Full3 和 Base3。0.1712 是三夜及单夜模型组合后的分数 |
| 表 3–5、表 9 | [主检验](../reports/v7/primary.csv)、[全部收益比较](../reports/v7/all_tests.csv)、[筛选校正](../reports/v7/max_stat.csv)、[压力测试](../reports/v7/stress.csv) |
| 表 6–7、图 2–3 | 普通组合逐日账本（逐日明细/数据未随仓库发布）、风险分支逐日账本（逐日明细/数据未随仓库发布）、相对净值（逐日明细/数据未随仓库发布） |
| 表 8 的事后补充分解 | [重放代码](源码/decision.py)、逐日明细（逐日明细/数据未随仓库发布）、[八项配对统计](源码/tables/decision.csv) |

年化净超额按 252 倍日净收益差均值计算。被动账户采用 ETF 公开持仓与申赎清单估算权重，按相同交易窗口和费用模拟。全部结论限于历史模拟。原研究已经固定[新样本验证规则](../v7/forward.md)，本文没有使用新增交易日。

### 组合名称

| 正文简称 | 代码名称 | 变化 |
|---|---|---|
| 原早盘、原尾盘 | Early、Late | V6 的 NightOnly_dynamic 使用各自的成交窗口 |
| 原信号换窗 | Shift | 保留 V6 原信号，延后普通订单并使用新窗口流动性统计 |
| 前收五日、早盘五日 | Prior5、Open5 | 预测期限、参数、早盘数据可用性筛选和约束相同，输入为 251 列或 278 列 |
| 多期限主方案 | Main | 按 20%、40%、40% 合成一、五、十日分数 |
| 主方案不平滑、仅用新增信号 | Fast、NewOnly | 去除平滑，或仅使用每标准差 15 bp 的新增分数 |
| 收紧、加罚 | Guard、Protect 后缀 | [事后风险分支](../v7/risk_exploration.md)，Open5Guard 为探索候选 |

## 重建

在项目根目录执行以下命令。现成的表格和矢量图已随 TeX 源码保存。只修改文字时可跳过前两步，直接编译，不需要下载数据或连接 Colab。

1. 核对原项目。命令末尾的 `FAIL` 表示收益未通过多重检验，计算核对状况看各条 `PASS` 以及退出码。

```sh
sh v7/reproduce.sh --check
```

2. 在项目的本地 Python 环境中重建图表。脚本只更新本目录的图、表和逐日分解，沿用既有预测，不改动冻结模型和原始账本。作图使用 macOS 华文黑体，其他平台可安装 Noto Sans CJK SC。原正式拟合在 Colab CPU 完成。

```sh
.venv/bin/python -B 论文/源码/prepare.py
.venv/bin/python -B 论文/源码/decision.py --smoke
.venv/bin/python -B 论文/源码/decision.py
```

3. 使用 XeLaTeX 编译两次，在临时目录生成独立的 main.pdf。下列命令不会替换本目录已有的论文。

```sh
cd 论文/源码
out=$(mktemp -d)
xelatex -interaction=nonstopmode -halt-on-error -output-directory="$out" main.tex
xelatex -interaction=nonstopmode -halt-on-error -output-directory="$out" main.tex
printf '%s\n' "$out/main.pdf"
```

## 如何复查新增分解

`decision.py` 对照 702 个交易日的 Open5、Prior5 原始记录和日终权重，仅记录成交流程返回的持股变化。沿用开盘退出的调出股和缺少有效参照价的普通成交均保留开盘价。两个参照价分别取 09:40 和 09:45 的五分钟线末价，后一个价格仅供事后分解。两个时点都不改变模型、订单和成交。

明细中的 `open` 为相对开盘的时点项，`pre940 + post940` 与 `pre945 + post945` 均逐日等于同账户的 `open`。`ordinary` 为有普通成交的股票数，`miss940` 和 `miss945` 为其中缺有效参照价的个数。对 Open5 减 Prior5 的对应列取日均值并乘 25,200，得到年化百分点。汇总表以 `pp` 记录该数，`lo/hi` 为 HAC10 区间，`boot_lo/boot_hi` 为 20 日移动区块的 95% 区间。`interaction` 另按 (Open5Guard − ShiftGuard) − (Open5 − Shift) 计算。

按开盘价衡量的时点差额为 0.502 个百分点，其中 0.450 个百分点对应决策前的价格变动。换成决策价后的时点差额为 0.052 个百分点。两种账户的年化净收益差始终是 0.437 个百分点。该分解是论文写作期间追加的事后诊断，八项检验在表 8 内作 Holm 校正，原先的 63 项收益比较与两项主检验单独保留。

