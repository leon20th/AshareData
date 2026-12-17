# 公告正文与新闻向量 v1

从仓库根目录运行 `bash AshareData/datautils/start_text_emb.sh`。历史任务在
`text-emb` 会话中运行，重启同一脚本会续跑。日志在
`AshareData/dataset/built_data/text_emb_v1/run.log`。
历史任务依赖新浪回填库，先试算一批公告，再处理财联社、东财全量新闻，
最后按新浪 docs.rowid 追赶正文，每 180 秒检查一次。源库不能重排行号或替换。
若重建源库或变更模型、切片策略、股票编号，需使用新的向量目录重建。

每日 run.sh 在巨潮后执行 sina_text 和 text_emb。新浪按上次成功日回看
7 天，首跑从当天回看 7 天。只匹配 HTML，缺失、附件和短正文不编码。
新闻检查最近 14 个文件以及上次成功之后的日期。修改更早新闻后重启历史任务。
追加文件只存 FP16，SQLite 保存索引。中断后未提交的尾部数据不可见，
重跑可能留下少量空洞。不要单独移动向量或索引。

每个数据加载 worker 分别创建读口。公告按发布日期的下一交易日对齐，
新闻以北京时间 15 点为界，盘后顺延。14 点半决策时传入前一交易日的索引。
按原始发布时间回放，历史修订和实际采集延迟未做时间点快照。

```python
from AshareData.datautils.dataloaders.text_emb import TextEmbeddings

reader = TextEmbeddings()
reader.preload(end_idx, days=30, max_mb=256)  # 可选，每个 worker 的向量预算，另有索引开销
ann, ann_n = reader.batch(trade_date_idx, code_idx, 'ann')
news, news_n = reader.batch(trade_date_idx, code_idx, 'news')
parts = reader.document('ann', announcement_id, chunks=True)
reader.close()
```

两路形状均为广播后的索引形状加 768 维。计数为零时向量全零，
训练时请用计数做掩码，回填期间缺失也可能是尚未处理。文档 ID 为巨潮
announcementId、财联社 id 或东财 code，来源分别为 ann、cls、em。
每 400 token 切片，片段归一化后等权平均并重新归一化，股票日内按文档
等权平均再归一化。无股票标签的新闻只保留文档向量。既有标题向量和基座
输入维度保持不变。

## 暂停每日向量更新

向量目录存在 `pause_daily` 文件时，update_all 保留新浪正文抓取并跳过 text_emb。
历史抓取结束后，在仓库根目录一次性运行以下命令，完成后自动退出。
确认成功后删除该标记即可恢复每日增量。带 --watch 的 tmux 启动脚本会持续轮询。

```bash
PYTHONPATH=. .venv/bin/python -u AshareData/datautils/dataloaders/feature_build/build_text_emb.py --history
```
