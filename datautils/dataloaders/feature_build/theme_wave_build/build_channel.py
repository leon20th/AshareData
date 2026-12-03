#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""股票级通道表（stock_day_channel.parquet）：跌停(ch=1) / 高换手 top200(ch=2)，
含题材归属 gap（回填陈旧度）。

抽取自 hot_map_20261022/diag_staleness.py 的构建段（其后的诊断部分不搬，
故不依赖 theme_day.parquet），逻辑逐行保持原样。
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
N_SLOT = 200

tds = a_open.trade_date_list
pos = {d: j for j, d in enumerate(tds)}

print("[1] 扫 K 线 …")
k = (pl.scan_csv(FILES, schema_overrides={"date": pl.Utf8, "code": pl.Utf8},
				 extra_columns="ignore")
	   .select(["date", "code", "turn", "amount", "isST", "tradestatus"])
	   .filter((pl.col("isST") == 0) & (pl.col("tradestatus") == 1))
	   .collect().to_pandas())
k["date"] = k.date.str.replace("-", "")
k["code"] = k.code.str[-6:]
k = k[k.date.isin(pos)].drop_duplicates(["date", "code"])
k["turn"] = pd.to_numeric(k.turn, errors="coerce")
k = k.dropna(subset=["turn"])
k["tdi"] = k.date.map(pos).astype(int)
fd = pd.read_parquet(f"{OUT}/first_date.parquet")
fd["code"] = fd.code.astype(str).str.zfill(6)
fd["ftdi"] = fd.first_date.str.replace("-", "").map(pos)
k = k.merge(fd[["code", "ftdi"]], on="code", how="left")
k = k[(k.tdi - k.ftdi.fillna(-999)) >= 5]
print(f"    {len(k):,} 行")

print("[2] 通道 + 归属 + 陈旧度 …")
u = pd.read_parquet(f"{B}/updown_limit.parquet")
u["code"] = u.code.astype(str).str.zfill(6)
u["tdi"] = u.date.map(pos)
u = u.dropna(subset=["tdi"])
u["tdi"] = u.tdi.astype(int)
lu = u[u.is_limit_up == 1][["tdi", "code"]].copy()
ld = u[u.is_limit_up == -1][["tdi", "code"]].copy()

pool = k.merge(lu.assign(_lu=1), on=["tdi", "code"], how="left")
pool = pool[pool._lu.isna()].copy()
pool["rk"] = pool.groupby("tdi").turn.rank(ascending=False, method="first")
br = pool[pool.rk <= N_SLOT][["date", "tdi", "code", "turn", "rk"]].copy()

mem = pd.read_parquet(f"{B}/kpl_theme_members.parquet")
mem["code"] = mem.code.astype(str).str.zfill(6)
mem["date"] = mem.date.astype(str)
mem["tdi"] = mem.date.map(pos)
mem = mem.dropna(subset=["tdi"])
mem["tdi"] = mem.tdi.astype(int)
mem = mem[mem.primary & (mem.entity_id > 0)][["tdi", "code", "entity_id"]].drop_duplicates()
mem = mem.sort_values(["tdi", "code"])
print(f"    br {len(br):,} 行")


def attach_gap(df_, ch):
	m = pd.merge_asof(df_.sort_values(["tdi", "code"]), mem, on="tdi", by="code",
					  direction="backward", tolerance=60)
	m = m.dropna(subset=["entity_id"]).copy()
	ml = mem.groupby(["code", "entity_id"]).tdi.max().rename("last_tdi").reset_index()
	m = m.merge(ml, on=["code", "entity_id"], how="left")
	m["gap"] = (m.tdi - m.last_tdi).astype(int)
	m["ch"] = ch
	return m


LD = attach_gap(ld, 1)
BR = attach_gap(br, 2)
ST = pd.concat([LD[["tdi", "code", "ch", "entity_id", "gap"]],
				BR[["tdi", "code", "ch", "entity_id", "gap", "turn", "rk"]]],
			   ignore_index=True)
ST["entity_id"] = ST.entity_id.astype(int)
ST.to_parquet(f"{OUT}/stock_day_channel.parquet", index=False)
print(f"[ch ok] stock_day_channel {len(ST):,} 行")
