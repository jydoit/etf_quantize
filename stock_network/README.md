# 股票层分布模型

在项目根目录运行。输入为已有的 `data/etf_stock_market/daily/{CN,HK}/<代码>.csv`。每个样本只看一只股票截至收盘日 t 的历史。模型返回 28 组 Z 分布、7 棵涨跌幅概率树和可供 ETF 层使用的股票向量。股票之间共享模型参数。

## 先用本地数据验证

建议使用 Python 3.10 或更高版本。已安装 PyTorch、NumPy 和 pandas 的环境可以直接使用本地训练代码。全新环境使用以下命令安装依赖。

```bash
python -m pip install -r requirements-stock.txt
```

先用四只股票单独试跑。以下步骤不访问网络。训练和验证各限制为两个 batch，仅用于确认流程能运行。

```bash
python -m stock_network.prepare --codes 000001.SZ 601919.SH 00788.HK 03900.HK --cache data/stock_network/demo_cache
python -m stock_network.train --cache data/stock_network/demo_cache --batch-size 4 --plan
python -m stock_network.train --cache data/stock_network/demo_cache --output data/stock_network/demo_run --batch-size 4 --epochs 1 --train-steps 2 --val-steps 2
```

全量本地运行可分三步执行。`prepare` 仅计算特征和标签，`train --plan` 报告有效样本和缺失字段，不更新参数。第三条命令会启动正式训练。

```bash
python -m stock_network.prepare --markets CN HK
python -m stock_network.train --train-end 20251231 --val-end 20261001 --plan
python -m stock_network.train --train-end 20251231 --val-end 20261001 --batch-size 8 --epochs 5
```

默认设备按 CUDA、Apple MPS、CPU 顺序选择。可以用 `--device cpu` 显式指定。长序列注意力开销随长度平方增长，显存有限时先减小 `--batch-size`，或用 `--max-tokens 360` 缩短输入。默认上限为 1440 个交易日，至少保留 30 天。默认 `--workers 0`，可按磁盘与内存情况调整。

## 数据质量与可选补数

A 股成交量从手乘 100 得股，港股原单位为股。使用 `log1p(成交股数)`。A 股采用 [daily_basic](https://tushare.pro/document/2?doc_id=32) 的 `turnover_rate`，按无限售流通股本计算。港股采用 [hk_daily_adj](https://tushare.pro/document/2?doc_id=339) 的 `turnover_ratio`，按总股本计算。两者分别在各自股票的时间序列内标准化。

可在日线中提供换手率和 `adj_factor`，也可放在 `<root>/daily_basic/<市场>/<代码>.csv`。独立个股因子文件可放在 `<root>/adj_factor/<市场>/<代码>.csv`。文件均须有 `ts_code,trade_date`，同名字段优先取 daily_basic，其次独立因子，再次日线。按日期对齐，禁止重复代码日期。不要使用 ETF 自身的复权因子。默认根目录为 `data/etf_stock_market`。

可选补数脚本只查询现有个股日线涉及的代码和期间。第一条本地预览，第二条才会访问 Tushare，需配置 Token 与相应接口权限。完整缓存默认跳过，增量或 `--refresh` 按单只股票整段重取，防止合并不同基准的因子。新结果不完整时保留该股已有文件并报告错误。补数后需重新生成训练缓存。

```bash
python -m stock_network.supplement --markets CN HK --plan
python -m stock_network.supplement --markets CN HK
python -m stock_network.prepare --markets CN HK --strict
```

严格模式要求每条实际日线都有正的复权因子与有效换手率。若失败，解决报错再开始训练。已有缓存的清单仅在准备成功时更新。缺少整列换手率时，普通模式把该组特征置零并把缺失标记置为 1。此时模型无法学习换手率的影响。

优先使用相邻两日个股复权因子之比衔接 OHLC。设初始乘数为 1，后续乘数依次乘 `factor[t] / factor[t-1]`。相邻因子缺失时，改乘 `close[t-1] / pre_close[t]`，避免重复调整。[A 股日线](https://tushare.pro/document/2?doc_id=27) 明确将昨收标为除权价，[港股日线](https://tushare.pro/document/2?doc_id=192) 仅标昨收。港股使用昨收衔接属于近似方案，遇到分红、送股等事件应优先使用独立因子。若两种方式都无法衔接，停止准备并报告股票代码。

## 样本与标签

默认每个市场取本次所选股票交易日期的并集，在每只股票的首末记录之间对齐。若所选股票很少或全市场某天缺失，建议传入 `--calendar-dir 目录`，其中 `CN.csv`、`HK.csv` 使用 `cal_date,is_open`（1 表示开市）或一列 `trade_date`。日期均用 YYYYMMDD。按交易日处理空档，不跨过停牌日压缩预测期。

- 当天 OHLC 有效，累计至少 30 个有效交易日，且之后有 7 个市场交易日，才可作为样本锚点。第一条样本最早在第 30 天收盘后预测第 31 天起的七个区间。若所有未来区间均无效则排除。
- 每日输入依次包括复权开盘、收盘、最高、最低、对数成交股数、换手率。窗口为 1、3、7、14、21、…、357、360，共 54 个。每个窗口的六个 Z 值按上述顺序排列，末尾为六个缺失标记，共 330 维。
- 特征使用 `(当日值 - 历史均值) / 历史标准差`，统计区间不含当日。采用总体标准差。1 日窗口用上一日数值作均值，借用 3 日有效标准差。较长窗口尚未积累够天数时沿用最近可用短窗口的结果。统计时忽略缺失观测，缺少当日输入时沿用上一有效 Z，方差为零时沿用上一有效尺度，最初没有统计值时填零。所有填充均只使用历史信息。
- 设复权价为 H、C，对 h = 1…7 定义 `P_h = max(H[t+1], …, H[t+h])`。每个预测期都以 t 为基准，h=7 表示未来七天的最高价。
- 对 N ∈ {3, 7, 14, 28}，`Z[h,N] = (mean(H[t-N+1:t+1]) - P_h) / std(H[t-N+1:t+1])`，切片右端不含。未来峰值越高，Z 越小。
- `R[h] = P_h / C[t] - 1`。标签存小数，0.001 表示 0.1%。过去窗口缺最高价或标准差为零时屏蔽该 Z 目标。未来窗口内缺任一最高价时，屏蔽受影响的两类目标。缺失标签以 NaN 表示，不参与对应损失。
- 默认训练标签截止 2025-12-31，验证标签从 2026-01-01 开始。两个日期区间均要求从第 1 天到第 7 天的预测日期全部落在区间内。验证输入可使用此前历史。`--train-start`、`--train-end` 和 `--val-end` 均限定标签日期。若需要独立测试，另保留验证期之后的数据。
- 样本池来自本地已有个股文件。它涵盖清单中股票的上市历史，未按每一天是否进入 ETF 篮子筛选。策略回测应另行对齐当天可知的篮子。

## 网络、概率和输出

`dataset.py` 以只读源文件的内存映射加载切片。每轮打乱股票和各自样本，逐股轮流分到各个 batch，每条样本恰好出现一次。单只股票有 n 条样本且一轮有 K 个 batch 时，会分布到 min(n,K) 个 batch。股票数量少或分布极不均衡时，同一批仍可能重复。按批内最长序列右侧补齐，注意力忽略填充。

`model.py` 以首个预测日为距离零点，最近输入距离为 1，位置编码使用 5、10、15、30、60、90、180、360 天正弦和余弦，额外加入距离除以 1440 区分跨年周期。默认三层预归一化残差 Transformer，取最近有效日向量。注意力只在已观测历史内双向计算。35 个任务各自使用一个门控网络混合 4 个共享专家。

- 每个 Z 任务默认使用 3 个高斯分量。模型输出混合 logits、均值和正标准差，形状为 `[B,7,4,K]`。`gmm_cdf(out, z)` 计算 Z 不超过给定值的概率。
- 每个收益任务根节点左边为上涨或持平，右边为下跌。各方向下一层右分支为绝对幅度达到下一档，左分支为停止。默认深度 100，每档 0.1 个百分点，末档包含绝对值至少 10% 的全部概率。可用 `--tree-depth 300` 将尾档改为 30%。
- `tree_probabilities(out)` 返回两个方向的 `directions`、达到各阈值的累计概率 `tails` 和区间概率 `leaves`。方向 0 为涨，1 为跌。例如 `tails[:, 6, 0, 9]` 表示未来七天最高涨幅至少 1% 的概率。`leaves[:, 6, 0, 9]` 表示涨幅在 [0.9%, 1%) 的概率。每个期限各自输出分布，未强制不同期限之间的单调性。
- 训练损失为两个任务族各自有效标签上的平均负对数似然加权求和，分别用 `--z-weight` 和 `--return-weight` 调整，默认均为 1。树损失取目标叶子的完整路径概率。使用 AdamW 和梯度裁剪。

每只股票按输入内容和日历生成独立缓存，变更后再次准备会保留旧版本。以约 512 万行估算，一版 float32 特征与标签约占 7.5 GB，另有少量索引和元数据。默认训练目录 `data/stock_network/run` 保存 `best.pt`、`last.pt` 和 `metrics.jsonl`。新实验请换 `--output`。续训时保留原缓存、切分、网络与优化参数，`--epochs` 指总轮数。

```bash
python -m stock_network.train --train-end 20251231 --val-end 20261001 --batch-size 8 --epochs 10 --resume data/stock_network/run/last.pt
```

后续 ETF 层可加载验证损失最低的模型，传入与训练一致的历史特征与掩码。以下示例中的 batch 来自 `collate_stocks`，张量在 CPU 上。

```python
import torch
from stock_network.model import ModelConfig, StockModel, tree_probabilities

saved = torch.load("data/stock_network/run/best.pt", map_location="cpu", weights_only=True)
model = StockModel(ModelConfig(**saved["config"]))
model.load_state_dict(saved["model"])
model.eval()
with torch.no_grad():
    out = model(batch["x"], batch["distances"], batch["padding_mask"])
    stock_vectors = out["embedding"]
    p_up_1pct_in_7_days = tree_probabilities(out)["tails"][:, 6, 0, 9]
```

离线测试可运行 `python -m unittest discover -s tests -b`。测试使用模拟行情和临时目录。
