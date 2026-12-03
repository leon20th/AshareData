#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""上市首日表（first_date.parquet）：每 code 的最早数据日。

抽取自 hot_map_20261022/filter_check.py 的缓存构建段（逐行保持原样）。
"""
import glob

import polars as pl

FILES = sorted(glob.glob(
	"/home/leon/TradingMan/AshareData/dataset/kline_data/daily_kline_ts/*.csv"))
CACHE = "/data/TradingMan/agent_scratch/hot_map_20261022/first_date.parquet"

first = (pl.scan_csv(FILES, schema_overrides={"date": pl.Utf8, "code": pl.Utf8},
					 extra_columns="ignore")
		 .select(["date", "code"])
		 .group_by("code").agg(pl.col("date").min().alias("first_date"))
		 .collect().to_pandas())
first["code"] = first.code.str[-6:]
first.to_parquet(CACHE, index=False)
print(f"[fd ok] first_date {len(first):,} 只")
