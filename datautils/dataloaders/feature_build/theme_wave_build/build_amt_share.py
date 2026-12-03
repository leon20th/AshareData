#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""题材池成交额占大盘比例表（theme_amt_share.parquet）。

口径 = 既有特征 amt_share（build_hotmap_v1.py C 块「池全部成员成交额占比」）：
    amt_share(t) = Σ_{c ∈ pool(t)} amount(t, c) / Σ_全市场 amount(t)
pool(t) = 波内累积池（primary 事件累计并集，归零断波重置 —— 与 theme_state_causal
的 w_* 同口径）。输入用每日追新的 kline CSV / kpl_theme_members（不依赖过期的 k_ff_panel）。
"""
import glob
import sys

import pandas as pd
import polars as pl

sys.path.insert(0, "/home/leon/TradingMan")
from AshareData.utils.exchanges_utils import a_open  # noqa: E402

OUT = "/data/TradingMan/agent_scratch/hot_map_20261022"
B = "/home/leon/TradingMan/AshareData/dataset/built_data/misc"
FILES = sorted(glob.glob(
	"/home/leon/TradingMan/AshareData/dataset/kline_data/daily_kline_ts/*.csv"))

tds = a_open.trade_date_list
pos = {d: j for j, d in enumerate(tds)}

print("[1] 扫 K 线取成交额 …")
k = (pl.scan_csv(FILES, schema_overrides={"date": pl.Utf8, "code": pl.Utf8},
				 extra_columns="ignore")
	   .select(["date", "code", "amount"])
	   .collect().to_pandas())
k["date"] = k.date.str.replace("-", "")
k["code"] = k.code.str[-6:]
k = k[k.date.isin(pos)].drop_duplicates(["date", "code"])
k["tdi"] = k.date.map(pos).astype(int)
k["amount"] = pd.to_numeric(k.amount, errors="coerce").fillna(0.0)
AMT = dict(zip(zip(k.tdi, k.code), k.amount))
MKT = k.groupby("tdi").amount.sum().to_dict()
print(f"    {len(k):,} 行 | 市场日 {len(MKT):,}")

print("[2] 池内成交额占比（归零断波 · 波内累积池）…")
mem = pd.read_parquet(f"{B}/kpl_theme_members.parquet",
					  columns=["code", "trade_date_idx", "entity_id", "primary"])
mem = mem[(mem.entity_id > 0) & mem.primary]
mem["code"] = mem.code.astype(str).str.zfill(6)
ROWS = []
for e, g in mem.groupby("entity_id"):
	byl = {int(t): set(x.code) for t, x in g.groupby("trade_date_idx")}
	pool, prev = set(), None
	for t in sorted(byl):
		if prev is not None and t > prev + 1:
			pool = set()                      # 归零断波：中间空日 ⇒ 新波重置池
		pool |= byl[t]
		mkt = MKT.get(int(t), 0.0)
		if mkt > 0:
			a = sum(AMT.get((int(t), c), 0.0) for c in pool) / mkt
			ROWS.append((int(e), int(t), a))
		prev = t
S = pd.DataFrame(ROWS, columns=["entity_id", "tdi", "amt_share"])
S.to_parquet(f"{OUT}/theme_amt_share.parquet", index=False)
print(f"[ok] theme_amt_share {len(S):,} 行 | {S.entity_id.nunique()} 题材 | "
	  f"占比中位 {S.amt_share.median() * 100:.2f}%")
