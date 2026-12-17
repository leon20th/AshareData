# 全市场基本面

每日行情更新的 `fundamentals` 步骤调用 `AshareData/datautils/market_fundamentals.py`。
`--full` 重抓报告期和分红，复用当天已经查过的审计。`--resume` 还可复用当天成功下载的分区。

原始响应按接口写入 `dataset/scrap_data/tushare_fundamentals/`。
发布目录为 `dataset/built_data/fundamentals/`。一次构建写入一个新目录，完成后原子切换
`current`，保留上一版。跨表查询先调用 `current(DATASET)` 固定一个版本。直接读文件时使用目录下的同名链接，避免递归扫描隐藏目录重复计数。

| 文件 | 含义 |
|---|---|
| stocks.parquet | 股票代码、行业、快照日期、整股和各表的数据指纹 |
| finance.parquet | 合并财务指标、利润表和现金流量表，保留报告期和披露日期 |
| audit.parquet | 审计意见 |
| dividend.parquet | 分红预案和实施记录 |
| forecast.parquet | 业绩预告 |
| pledge.parquet | 质押统计 |
| valuation.parquet | 每日估值 |
| features.parquet | 每只股票每个采集日一行，包含财务、估值和事件指标 |

六张明细表按股票保留版本。`observed_from` 表示本地首次记录该版本的日期，
`observed_until` 是失效日期，不含当天。筛选当前记录用 `observed_until IS NULL`。
同日重跑覆盖当天版本。无记录与数值为零含义不同。

## 模型读取

```python
from datetime import date
import polars as pl
from AshareData.datautils.dataloaders.fundamentals import scan_features

day = date(2026, 12, 17)
panel = scan_features(before=day).sort("asof").group_by("code").last().collect()
```

`code` 为六位字符串。`asof` 是上海时区的采集日期，按日记录，不支持盘中逐时回放。
训练或盘中推理时使用严格早于目标交易日的观测。首次迁移之前的修订版本不能由最新财务报表还原。
财务指标保留上游单位，金额以元计，增长率和资产负债率按百分点记录。
