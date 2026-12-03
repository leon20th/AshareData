"""落盘：题材「波」表 + 波内每票每日状态表（如实记录，不过滤）。

产物
  theme_waves.parquet  一行一个波：区间/峰/规模/文本（波名·事件名·原因）
  wave_state.parquet   一行 = (波, 交易日, 股票)：4 状态 + 通道属性

规则
  峰   = n_lu ≥ 3 且为 ±10 日窗口最大，峰间隔 ≥8 日
  起点 = 峰前最后一个 n_lu == 0 的次日
  终点 = 峰后第一次「连续 3 天 n_lu ≤ max(1, floor(peak/10))」；遇下一峰则截断
  池子 = 波内曾涨停过的票的累计并集（单调增长，波末封口）
  状态 = 0涨停 / 1跌停 / 2高换手 / 3其他（在池内但今日不在任何通道）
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
FILES = sorted(glob.glob("/home/leon/TradingMan/AshareData/dataset/kline_data/daily_kline_ts/*.csv"))

tds = a_open.trade_date_list
pos = {d: j for j, d in enumerate(tds)}
T = len(tds)
print(f"日历 {T} 日")

# ---------- 1) 归属 & 事件文本 ----------
mem = pd.read_parquet(f"{B}/kpl_theme_members.parquet")
mem["code"] = mem.code.astype(str).str.zfill(6)
mem["date"] = mem.date.astype(str)
mem["tdi"] = mem.date.map(pos)
mem = mem.dropna(subset=["tdi"])
mem["tdi"] = mem.tdi.astype(int)
mem = mem[mem.primary & (mem.entity_id > 0)][["date", "tdi", "code", "entity_id"]].drop_duplicates()

ev = pd.read_parquet(f"{B}/kpl_events.parquet")
ev["code"] = ev.code.astype(str).str.zfill(6)
ev["date"] = ev.date.astype(str)
ev["tdi"] = ev.date.map(pos)
ev = ev.dropna(subset=["tdi"])
ev["tdi"] = ev.tdi.astype(int)
ev = ev[["tdi", "code", "zs_name", "segment", "industry", "reason_txt"]]

ent = pd.read_parquet(f"{B}/kpl_theme_entities.parquet")
nmap = dict(zip(ent.entity_id, ent.name_cur))
mem = mem.merge(ev, on=["tdi", "code"], how="left")

# ---------- 2) 通道（跌停 / 换手 top200）----------
st = pd.read_parquet(f"{OUT}/stock_day_channel.parquet")
LDSET = {t: set(g.code) for t, g in st[st.ch == 1].groupby("tdi")}
TOPSET = {t: set(g.code) for t, g in st[st.ch == 2].groupby("tdi")}
TOPK = {(r.tdi, r.code): r.rk for r in st[st.ch == 2].itertuples()}
print(f"跌停 {int((st.ch==1).sum()):,} | 换手 {int((st.ch==2).sum()):,}")

# ---------- 3) 全市场换手/成交额（给所有状态配属性）----------
print("[3] 扫 K 线取 turn/amount …")
k = (pl.scan_csv(FILES, schema_overrides={"date": pl.Utf8, "code": pl.Utf8}, extra_columns="ignore")
       .select(["date", "code", "turn", "amount", "isST", "tradestatus"])
       .filter((pl.col("isST") == 0) & (pl.col("tradestatus") == 1))
       .collect().to_pandas())
k["date"] = k.date.str.replace("-", "")
k["code"] = k.code.str[-6:]
k = k[k.date.isin(pos)].drop_duplicates(["date", "code"])
k["tdi"] = k.date.map(pos).astype(int)
k["turn"] = pd.to_numeric(k.turn, errors="coerce")
k["amount"] = pd.to_numeric(k.amount, errors="coerce")
k["rk"] = k.groupby("tdi").turn.rank(ascending=False, method="first")
ATTR = {(r.tdi, r.code): (r.turn, r.amount, r.rk) for r in k.itertuples()}
print(f"    {len(k):,} 行")

u = pd.read_parquet(f"{B}/updown_limit.parquet")
u["code"] = u.code.astype(str).str.zfill(6)
u["tdi"] = u.date.map(pos)
u = u.dropna(subset=["tdi"])
u["tdi"] = u.tdi.astype(int)
LIM = {(r.tdi, r.code): (r.consecutive_days, r.first_limit_min, r.seal_pct, r.open_count)
       for r in u[u.is_limit_up == 1].itertuples()}

# ---------- 4) 建波 ----------
g2 = mem.groupby(["entity_id", "tdi"]).size().rename("n").reset_index()
MEMSET = {(e, t): set(g.code) for (e, t), g in mem.groupby(["entity_id", "tdi"])}
ROWS, STATES = [], []
wid = 0
for eid, g in g2.groupby("entity_id"):
    n = g.set_index("tdi").n.reindex(range(T), fill_value=0).to_numpy()
    peaks = []
    for i in range(T):
        if n[i] >= 3 and n[i] == n[max(0, i - 10):i + 11].max():
            if not peaks or i - peaks[-1] > 8:
                peaks.append(i)
    GE = mem[mem.entity_id == eid]
    for pi, p in enumerate(peaks):
        thr = max(1, n[p] // 10)
        stt = next((j + 1 for j in range(p, -1, -1) if n[j] == 0), 0)
        stop = peaks[pi + 1] - 1 if pi + 1 < len(peaks) else T - 1
        end = stop
        for j in range(p, min(T - 4, stop)):
            if all(n[j + x] <= thr for x in range(4)):
                end = j
                break
        if end < stt:
            continue
        wid += 1
        days = list(range(stt, end + 1))
        pool, prev_pool = set(), set()
        sev = GE[(GE.tdi >= stt) & (GE.tdi <= end)]
        for t in days:
            pool |= MEMSET.get((eid, t), set())
            for c in pool:
                lu = c in MEMSET.get((eid, t), ())
                ch = 0 if lu else (1 if c in LDSET.get(t, ()) else (2 if c in TOPSET.get(t, ()) else 3))
                at = ATTR.get((t, c), (np.nan, np.nan, np.nan))
                lm = LIM.get((t, c), (np.nan, np.nan, np.nan, np.nan))
                STATES.append((wid, eid, t, c, ch, at[0], at[1], at[2],
                               lm[0], lm[1], lm[2], lm[3], 0 if c in prev_pool else 1))
            prev_pool = set(pool)
        seg = sev.segment.dropna().astype(str)
        seg = seg[seg != "无"]
        rsn = sev.reason_txt.dropna().astype(str)
        rsn = rsn[rsn != "无"]
        pday = sev[sev.tdi == p]
        ROWS.append(dict(
            wave_id=wid, entity_id=eid, theme_name=nmap.get(eid, ""),
            start_date=tds[stt], start_tdi=stt, end_date=tds[end], end_tdi=end,
            length=len(days), peak_tdi=p, peak_date=tds[p], peak_height=int(n[p]),
            peak_pos=p - stt,
            wave_index=pi + 1,
            gap_from_prev_peak=(p - peaks[pi - 1]) if pi > 0 else 0,
            gap_from_prev_end=(stt - tds.index(tds[peaks[pi - 1]])) if False else
            ((stt - (peaks[pi - 1])) if pi > 0 else 0),
            pool_size=len(pool), total_lu_events=int(sum(len(MEMSET.get((eid, t), ())) for t in days)),
            n_codes=len(set(sev.code)), max_board=int(sev.boards.max()) if "boards" in sev else 0,
            wave_name=pday.zs_name.mode().iloc[0] if len(pday) and pday.zs_name.notna().any() else "",
            segment_top=seg.mode().iloc[0] if len(seg) else "",
            reason_top=rsn.mode().iloc[0] if len(rsn) else "",
            industry_top=sev.industry.dropna().astype(str).mode().iloc[0]
            if sev.industry.notna().any() else "",
        ))

W = pd.DataFrame(ROWS)
S = pd.DataFrame(STATES, columns=["wave_id", "entity_id", "tdi", "code", "ch", "turn", "amount",
                                  "mkt_rank", "boards", "first_limit_min", "seal_pct",
                                  "open_count", "is_new_entry"])
S["date"] = S.tdi.map({j: d for d, j in pos.items()})
W["is_bucket"] = ((W.pool_size > 100) | (W.length > 60)).astype(int)
W.to_parquet(f"{OUT}/theme_waves.parquet", index=False)
S.to_parquet(f"{OUT}/wave_state.parquet", index=False)
print(f"\n[ok] theme_waves {len(W):,} 行 | wave_state {len(S):,} 行")
print(W[["length", "peak_height", "pool_size", "n_codes"]].describe(
    percentiles=[.5, .9, .99]).round(1).to_string())
print(f"\n桶题材波（pool>100 或 len>60）：{int(W.is_bucket.sum())} ({W.is_bucket.mean():.1%})")
print("\n波名/事件名示例：")
print(W.sample(6, random_state=0)[["theme_name", "wave_name", "segment_top", "reason_top",
                                   "peak_date", "peak_height", "pool_size"]].to_string(index=False))
