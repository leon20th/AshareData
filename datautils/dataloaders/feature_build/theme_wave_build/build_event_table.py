"""L0 稀疏事件表（唯一真相）：一行 = (date, code, channel)。

设计里说的「稀疏事件行」就是这个 —— 不再把 3×200 槽铺成稠密矩阵，
而是一天只落实际占用的大约 300 行。

三通道（互斥，优先级 涨停 > 跌停 > 高换手）：
  ch0 涨停   : updown_limit is_limit_up == 1
  ch1 跌停   : updown_limit is_limit_up == -1
  ch2 高换手 : 非涨停股中自由流通换手全市场前 200（剔 ST / 停牌 / 上市 <5 日）

归属：当日 primary 隶属优先；跌停/高换手回退 ≤60 交易日内最近一次 primary，
     未归属的照样保留（entity_id = -1），L0 层不做过滤。

产物：stock_day_event.parquet
"""
import glob
import sys

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, "/home/leon/TradingMan")
from AshareData.utils.exchanges_utils import a_open  # noqa: E402

OUT = "/data/TradingMan/agent_scratch/hot_map_20261022"
B = "/home/leon/TradingMan/AshareData/dataset/built_data/misc"
FF = "/home/leon/TradingMan/AshareData/dataset/kline_data/daily_kline_ts/_aux/free_float.parquet"
FILES = sorted(glob.glob("/home/leon/TradingMan/AshareData/dataset/kline_data/daily_kline_ts/*.csv"))
N_SLOT = 200

tds = a_open.trade_date_list
pos = {d: j for j, d in enumerate(tds)}

# ---------- 1) 市场面板 ----------
print("[1] 扫 K 线 …")
K0 = (pl.scan_csv(FILES, schema_overrides={"date": pl.Utf8, "code": pl.Utf8}, extra_columns="ignore")
        .select(["date", "code", "turn", "amount", "pctChg", "isST", "tradestatus"])
        .collect().to_pandas())
K0["date"] = K0.date.str.replace("-", "")
K0["code"] = K0.code.str[-6:]
K0 = K0[K0.date.isin(pos)].drop_duplicates(["date", "code"])
for c in ("turn", "amount", "pctChg"):
    K0[c] = pd.to_numeric(K0[c], errors="coerce")
K0 = K0.dropna(subset=["turn"])

ff = pd.read_parquet(FF)
ff["date"] = ff.date.astype(str)
ATTR = K0.merge(ff[["date", "code", "turnover_rate_f", "circ_mv"]], on=["date", "code"], how="left")
ATTR = ATTR.rename(columns={"turnover_rate_f": "turn_ff", "turn": "turn_old",
                            "pctChg": "pct", "amount": "amt", "circ_mv": "circ_mv_wan"})
ATTR["tdi"] = ATTR.date.map(pos).astype(int)
ATTR["rk_all"] = ATTR.groupby("tdi").turn_ff.rank(ascending=False, method="first")
ATTR = ATTR[["tdi", "code", "turn_old", "turn_ff", "amt", "pct", "circ_mv_wan", "rk_all"]]

# 排名用面板：剔 ST / 停牌 / 上市 <5 日（只影响「谁进 top200」，不影响事件属性）
fd = pd.read_parquet(f"{OUT}/first_date.parquet")
fd["code"] = fd.code.astype(str).str.zfill(6)
fd["ftdi"] = fd.first_date.str.replace("-", "").map(pos)
k = K0[(K0.isST == 0) & (K0.tradestatus == 1)].merge(fd[["code", "ftdi"]], on="code", how="left")
k = k[(k.date.map(pos) - k.ftdi.fillna(-999)) >= 5].copy()
k = k.merge(ff[["date", "code", "turnover_rate_f"]], on=["date", "code"], how="left")
k["tdi"] = k.date.map(pos).astype(int)
k["rk"] = k.groupby("tdi").turnover_rate_f.rank(ascending=False, method="first")
print(f"    属性面板 {len(ATTR):,} 行 | 排名面板 {len(k):,} 行")

# ---------- 2) 涨跌停 ----------
u = pd.read_parquet(f"{B}/updown_limit.parquet")
u["code"] = u.code.astype(str).str.zfill(6)
u["tdi"] = u.date.map(pos)
u = u.dropna(subset=["tdi"])
u["tdi"] = u.tdi.astype(int)
UC = ["tdi", "code", "consecutive_days", "first_limit_min", "last_limit_min",
      "seal_pct", "seal_value_wan", "open_count", "boards"]
lu = u[u.is_limit_up == 1][UC].copy()
ld = u[u.is_limit_up == -1][UC].copy()
lu["ch"] = 0
ld["ch"] = 1

# ---------- 3) 高换手通道 ----------
# ★ 互斥：涨停、跌停都不进换手通道（否则同一 (code,tdi) 会同时有 ch=1 与 ch=2）
LUTAG = pd.concat([lu[["tdi", "code"]], ld[["tdi", "code"]]]).drop_duplicates()
pool = k.merge(LUTAG.assign(_lu=1), on=["tdi", "code"], how="left")
pool = pool[pool._lu.isna()].copy()
# rk 全市场口径（1 = 换手最高），剔完涨停后按 rk 升序重排即得通道内序位
pool["rk_pool"] = pool.groupby("tdi").rk.rank(ascending=True, method="first")
br = pool[pool.rk_pool <= N_SLOT].copy()
br["ch"] = 2
for c in ("consecutive_days", "first_limit_min", "last_limit_min", "seal_pct",
          "seal_value_wan", "open_count", "boards"):
    br[c] = np.nan
br["rk_pool"] = br.rk_pool.astype(int)
print(f"[3] 涨停 {len(lu):,} 跌停 {len(ld):,} 高换手 {len(br):,}")

# ---------- 4) 合并 + 属性 ----------
ev = pd.concat([lu[UC + ["ch"]], ld[UC + ["ch"]],
                pd.DataFrame({"tdi": br.tdi.values, "code": br.code.values,
                              "ch": 2, "rk_pool": br.rk_pool.values})],
               ignore_index=True)
for c in UC[2:]:
    ev[c] = pd.to_numeric(ev[c], errors="coerce")
ev = ev.merge(ATTR, on=["tdi", "code"], how="left")
ev = ev.rename(columns={"rk_all": "rk"})
ev["ch_rank"] = ev.groupby(["tdi", "ch"])["rk"].rank(method="first")
ev["amt_yi"] = ev.amt / 1e8
ev["circ_mv_yi"] = ev.circ_mv_wan / 1e4
ev["n_boards"] = ev.consecutive_days.fillna(0).astype(int)
ev["first_min"] = ev.first_limit_min
ev["last_min"] = ev.last_limit_min
ev["open_cnt"] = ev.open_count
ev["seal_value_yi"] = ev.seal_value_wan / 1e4

# ---------- 5) 题材归属（未归属保留 entity_id=-1, gap=999）----------
mem = pd.read_parquet(f"{B}/kpl_theme_members.parquet")
mem["code"] = mem.code.astype(str).str.zfill(6)
mem["date"] = mem.date.astype(str)
mem["tdi"] = mem.date.map(pos)
mem = mem.dropna(subset=["tdi"])
mem["tdi"] = mem.tdi.astype(int)
mem = mem[mem.primary & (mem.entity_id > 0)][["tdi", "code", "entity_id"]].drop_duplicates()
mem["match_tdi"] = mem.tdi
memS = mem.sort_values(["tdi", "code"])

a = pd.merge_asof(ev.sort_values(["tdi", "code"]), memS[["tdi", "code", "entity_id", "match_tdi"]],
                  on="tdi", by="code", direction="backward", tolerance=60)
a["gap"] = a.tdi - a.match_tdi
# 涨停的题材标注就是当日 primary，不用回填；回填只适用于跌停 / 高换手
stale_lu = (a.ch == 0) & (a.gap > 0)
a.loc[stale_lu, "entity_id"] = np.nan
a.loc[stale_lu, "gap"] = np.nan
a["entity_id"] = a.entity_id.fillna(-1).astype(int)
a["gap"] = a.gap.fillna(999).astype(int)
assert (a.gap >= 0).all(), "gap 出现负值（回退匹配不应超前）"
print(f"[5] 归属：涨停 {int((a.ch == 0).sum()):,} 中精确命中 {int(a.gap.eq(0).mul(a.ch.eq(0)).sum()):,}")

E = a[["tdi", "code", "ch", "ch_rank", "rk", "turn_ff", "turn_old",
       "pct", "amt_yi", "circ_mv_yi", "n_boards", "boards", "first_min", "last_min",
       "seal_pct", "seal_value_yi", "open_cnt", "entity_id", "gap"]] \
    .sort_values(["tdi", "ch", "ch_rank"]).reset_index(drop=True)
E["date"] = E.tdi.map({j: d for d, j in pos.items()})
E = E[["date", "tdi", "code", "ch", "ch_rank", "rk", "turn_ff", "turn_old",
       "pct", "amt_yi", "circ_mv_yi", "n_boards", "boards", "first_min", "last_min",
       "seal_pct", "seal_value_yi", "open_cnt", "entity_id", "gap"]]
E = E.rename(columns={"boards": "boards_txt"})
E.to_parquet(f"{OUT}/stock_day_event.parquet", index=False)

# ---------- 6) 体检 ----------
print(f"\n[ok] stock_day_event {len(E):,} 行 | {E.tdi.nunique()} 日 | "
      f"{E.code.nunique()} 只 | {E.entity_id[E.entity_id > 0].nunique()} 题材")
print("\n每日行数：")
per = E.groupby("tdi").size()
print(f"  中位 {per.median():.0f} | P10 {per.quantile(.1):.0f} | P90 {per.quantile(.9):.0f} "
      f"| 最大 {per.max()} | 最小 {per.min()}")
print("\n各通道：")
g = E.groupby("ch").agg(行数=("code", "size"), 有题材=("entity_id", lambda s: (s > 0).mean()),
                        换手中位=("turn_ff", "median"), 涨跌中位=("pct", "median"),
                        成交额亿中位=("amt_yi", "median"))
g.index = ["ch0 涨停", "ch1 跌停", "ch2 高换手"]
print(g.round(3).to_string())
print("\n空值率：")
print((E.isna().mean() * 100).round(1).to_string())
print("\n样例（涨停）：")
print(E[E.ch == 0].head(3).to_string(index=False))
print("\n样例（高换手）：")
print(E[E.ch == 2].head(3).to_string(index=False))
