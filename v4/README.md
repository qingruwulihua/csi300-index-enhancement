# V4 多频 Alpha 与指数增强

[研究报告](../reports/v4/研究报告.md) · [实验约定](protocol.md) · [基准来源](weights.md)

本版本独立使用 v4、data/v4 和 reports/v4。旧版 src/09、src/10 和冻结文件保留作历史对照，未修补旧入口。需要二阶段时间截断时使用本目录的 residual.py，旧版输出不能混入新版。

## 用保存的预测复现

项目根目录执行。使用项目 .venv，额外依赖 clarabel 0.11.1、SciPy 1.18.1 和 matplotlib。重跑会更新本版本的派生表格。默认本地执行，不发起任何云端请求。

```sh
set -e
.venv/bin/python v4/verify_cloud.py
for stage in analysis backtest constrained margin robust_check risk_tests diagnose plot; do
    .venv/bin/python "v4/$stage.py"
done
```

verify_cloud 对原始归档校验 Colab 与本机的 14 个文件。自行重新训练后哈希会变化，旧校验清单仅适用于本次归档。analysis 只需保存的 panel、raw、market 与三个模型 NPZ。backtest 需要 weights.csv。constrained 和 margin 复用 scores.npz 和 passive.csv。diagnose 独立检查日期、开盘标签、IC、截断复算、未来扰动、成交费用及归因。报告文字对应本次运行，不会被脚本自动改写。

## 从底层数据重新训练

1. 在项目根运行 `.venv/bin/python v4/prepare.py` 和 `.venv/bin/python v4/factors.py`。前者读取原 Qlib 日线、V2 成分与三通道张量，后者对齐原 V2 手工因子。按 [weights.md](weights.md) 用缓存重建权重。按交易日与股票代码排序，日期整数 YYYYMMDD，stock 列对应 market.npz 的 codes。scores.npz 每个模型是日期乘股票矩阵，列顺序同 codes。缺失打分不替换为未来可评价股票。
2. 本次训练在 Colab L4 上运行，PyTorch 2.14.1+cu130、LightGBM 4.6.0。新建独立工作目录，复制 data/v4 下的 panel.npz、daily.npz、fac.npy 和 v4 下的 trees.py、deep.py、residual.py、robust.py 及原 src/colab_train_cnn1d.py。所有训练脚本以该目录为当前工作目录。下列命令也可在装有相应依赖的本地独立目录执行。使用新的空目录避免误用旧断点。

```sh
set -e
python trees.py --smoke
python deep.py --smoke
python trees.py
python deep.py
python residual.py
python robust.py
```

3. 取回 trees.npz、deep.npz、residual.npz、replica.npz、alternate.npz 及日志，分别存入独立复现实验的 data/v4 和 reports/v4。保留原始输出便于对比。然后从 analysis 开始运行。GPU 数值和软件版本会影响结果。

## 时间截断与模型

- t 日收盘后打分，收益标签使用 t+1 开盘至 t+h+1 开盘，h 为 1、3、5、10。按日缩尾标准化训练，使用原收益评价。每年扩展训练，要求 end 严格早于当年元旦。2023 年 A3 是二阶段专用折外预测。残差先筛选外层已成熟日期，按交易日 80/20 分出早停验证集，内层训练再次按成熟日截断。验证集最后成熟日期分别为 2023-12-29、2024-12-31、2025-12-31。
- A1/A3/A5/A10 使用 Alpha158 回归，Rank 为按日分组的 LambdaRank。Cal 为仅用折外排名的树校准，Cond 再加六个日内因子，ResCNN 用旧版残差网络。残差系数统一 0.75。单日 cnn 和五日跨日 TCN 从头训练，损失为平滑 L1 加 0.25 倍日内截面配对排序损失。主模型种子 42、102，稳健性种子 202、302、402。备用三通道为市场调整收益、绝对收益与按近似成交占比加权的价格路径偏离。
- Daily、TCN 分别平均各期限的截面标准分，再各占一半得到 Fusion。ICmix、IRmix、Ridge 基于过去最多 120 日、至少 60 日已成熟的折外预测计算，各自不足 60 日时等权。Ridge 允许负权重。2024 年前没有为这些组合提供回填结果。
- 显著性按交易日配对，HAC 滞后 10、移动区块长度 20、重复 3000 次。多重校正按结果表中相同基线与指标的候选族计算，策略对照表合并 54 项。各探索性扩展未共用一个全局校正，不应事后选择最小 p 值宣称独立发现。
- top 每日通常最多替换 5 只，buffer 对前 45 名内旧持仓保留。risk 和 cost 用近似解，socp 使用 Clarabel 二阶锥优化。分数每标准差对应三日 15 基点为固定建模假设，风险罚系数 120，非实测的收益校准。换手约束在被动超限时允许修复并记录。all_metrics.csv 中 net、te、ir 相对价格指数，active、active_te、active_ir 相对实际模拟的被动组合，proxy_diff 相对无成本静态权重收益。百分比以小数保存，turn 为双边倍数。top 和 buffer 不施加换手上限，relaxed 仅在约束策略中解释。alpha_daily.csv 的 top30、top60 和 bottom30 以基点计。regime.csv 的 mean 为条件日均收益差。持仓归档见 data/v4/holdings.npz 和 socp_*.npz。
