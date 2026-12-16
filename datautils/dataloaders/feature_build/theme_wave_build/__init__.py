#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""热门图题材波状态链（每日更新入口）。

链（顺序固定，上游产物供下游读）：
  build_first_date.py   上市首日表 first_date.parquet
  build_channel.py      股票级通道表 stock_day_channel.parquet（跌停/高换手 top200 + 归属 gap）
  build_event_table.py  L0 稀疏事件表 stock_day_event.parquet（三通道 + 题材归属）
  build_causal_state.py 4×4 因果状态 theme_state_causal.parquet + stock_theme_pos.parquet
  build_waves.py        波表 theme_waves.parquet + 波内逐股状态 wave_state.parquet

口径 = 2026-10-22 hot_map 落表原样（脚本逐行复制，仅 build_causal_state 的区间终点
T1 改为「交易日历末日」动态追新）。全量重算 + 因果构造 ⇒ 历史行逐位不变，每次只续新尾。
产物落 /data/TradingMan/agent_scratch/hot_map_20261022/（消费方路径不变）。

调用：build_all_feature 每日链；或手动 `python -c "from ... import update; update()"`。
"""
import json
import os
import subprocess
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = "/data/TradingMan/agent_scratch/hot_map_20261022"
B = "/home/leon/TradingMan/AshareData/dataset/built_data/misc"
STAGES = ["build_first_date.py", "build_channel.py", "build_event_table.py",
		  "build_causal_state.py", "build_waves.py", "build_amt_share.py", "build_daily.py"]


def update():
	t_all = time.time()
	for s in STAGES:
		t0 = time.time()
		print(f"[hotmap] {s} …", flush=True)
		r = subprocess.run([sys.executable, os.path.join(HERE, s)])
		if r.returncode != 0:
			raise RuntimeError(f"{s} 失败 rc={r.returncode}")
		print(f"[hotmap] {s} 完成 {time.time() - t0:.0f}s", flush=True)
	# meta：build 数据覆盖的最后一个交易日 —— 下游（题材池 tab）的「当天」口径基准，
	# 只跟 build 走、不看系统时间。
	mem = pd.read_parquet(f"{B}/kpl_theme_members.parquet", columns=["trade_date_idx"])
	meta = {"build_time": time.strftime("%Y-%m-%d %H:%M:%S"),
			"last_tdi": int(mem.trade_date_idx.max())}
	with open(f"{OUT}/theme_wave_build_meta.json", "w") as f:
		json.dump(meta, f, ensure_ascii=False)
	print(f"[hotmap] 题材波状态链全部完成 {time.time() - t_all:.0f}s"
		  f"（build 最后交易日 tdi {meta['last_tdi']}）")
