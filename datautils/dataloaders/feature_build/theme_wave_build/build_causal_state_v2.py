"""因果版题材状态表 v2（2026-12-09）：展示口径「跌停续池 + 容忍2」的特征化。

与 build_causal_state.py 的差别（唯一科学变量 = 波开合规则）：
  ★ v2 波规则：进池 = 涨停归因事件；续池 = 归因事件 或 池内成员当日跌停（仅续不进池）；
    连续 ≤TOL 个不活跃日不断池，超了整池清零重开（episode +1）。
  v1（build_causal_state.py）：当日归因家数为 0 即断波清池。
  状态行仍只在「有归因事件」的日子落（纯续池日无新事件不产行，w_ratio>0 断言保持）；
  w_age 按自然交易日跨容忍空窗计数。

三条因果红线与 v1 完全一致：
  ① t 日的转移只用 s ∈ [t-W, t-1]；② 波分割只用运行峰值（不用未来峰）；
  ③ 池子按 episode 重置（波结束后下一波重新计入池天数）。
v1 产物（theme_state_causal.parquet / stock_theme_pos.parquet）不动——已训模型口径逐位不变；
本脚本只新增 *_v2.parquet 供新实验对比。

产物：
  theme_state_causal_v2.parquet  (entity_id, tdi)：m00..m33 + w_*
  stock_theme_pos_v2.parquet     (code, tdi)：p_* + entity_id
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/leon/TradingMan")
from AshareData.utils.exchanges_utils import a_open  # noqa: E402

OUT = "/data/TradingMan/agent_scratch/hot_map_20261022"
B = "/home/leon/TradingMan/AshareData/dataset/built_data/misc"
T0 = 6673                    # 计算区间起点（KPL 起点）；终点 = 交易日历末日（动态追新）
O0 = 7101                    # 输出起点（通道数据完整，2020-01-03）
W = 5
TOL = 5                      # v2：连续 ≤TOL 个不活跃日不断池
                             # 2026-12-10 两轮扫描定档：软活跃度（7 种）与全跌日（6 种）
                             # 全部不如纯沉默线；TOL=5 = 用户语义「≤5 天复活=同一周期」
                             # 的精确实现（≤5td 快重启结构性归零：先导/脉冲链/余震 0/0/0），
                             # 超长波 89→116 全为真大周期（化工 457td/锂电池 382td 等）；
                             # TOL=6 只粘不赚（max 577）。展示层 display_pools 仍 tol=2。
MCOLS = [f"m{i}{j}" for i in range(4) for j in range(4)]

tds = a_open.trade_date_list
pos_of = {d: j for j, d in enumerate(tds)}
T1 = len(tds) - 1
days = np.arange(T0, T1 + 1)
D = len(days)

# ---------- 1) 题材成员（涨停事件归属表；pool 的唯一进池来源）----------
mem = pd.read_parquet(f"{B}/kpl_theme_members.parquet")
mem["date"] = mem.date.astype(str)
mem["tdi"] = mem.date.map(pos_of)
mem = mem.dropna(subset=["tdi"])
mem["tdi"] = mem.tdi.astype(int)
mem["code"] = mem.code.astype(str).str.zfill(6)
mem = mem[mem.primary & (mem.entity_id > 0) & mem.tdi.between(T0, T1)]
mem = mem[["tdi", "code", "entity_id"]].drop_duplicates()
# 非题材剔除（nontheme_registry 唯一事实源：状态/风格/财报/送转类伪题材，2026-12-10）
from AshareData.datautils.dataloaders.feature_build.nontheme_registry import filtered_ids  # noqa: E402
_nx = filtered_ids()
_n0 = mem.entity_id.nunique()
mem = mem[~mem.entity_id.isin(_nx)]
print(f"[0] 非题材剔除 {len(_nx)} 实体 | 题材 {_n0} → {mem.entity_id.nunique()}")
eids = np.sort(mem.entity_id.unique())
eidx = {e: j for j, e in enumerate(eids)}
print(f"[1] 成员 {len(mem):,} | {len(eids)} 题材 | {mem.code.nunique()} 只")

N = np.zeros((D, len(eids)), dtype=np.int32)
np.add.at(N, (mem.tdi.to_numpy() - T0, mem.entity_id.map(eidx).to_numpy()), 1)

# ---------- 2) 跌停表（v2 续池信号；全部票，不看当日归属）----------
E_all = pd.read_parquet(f"{OUT}/stock_day_event.parquet", columns=["tdi", "code", "ch"])
LD = {t: set(g.code) for t, g in E_all[E_all.ch == 1].groupby("tdi")}
print(f"[2] 跌停事件日 {len(LD):,} 天（续池信号）")

# ---------- 3) 通道状态（L0；不在通道 = 其他 = 3）----------
E = pd.read_parquet(f"{OUT}/stock_day_event.parquet",
                    columns=["tdi", "code", "ch", "n_boards", "entity_id"])
E = E[(E.entity_id > 0) & E.tdi.between(T0, T1)]

# ---------- 3b) 逐题材因果状态（v2 波规则）----------
print("[3] 逐题材滚因果状态（v2：跌停续池+容忍%d）…" % TOL)
ROW, POOL = [], {}
for e in eids:
    j = eidx[e]
    n = N[:, j]
    byl = {t: g.code.to_numpy() for t, g in mem[mem.entity_id == e].groupby("tdi")}
    start, pk, decay, ep, prev_pk, pool, gap = T0, 0, 0, 0, 0.0, set(), 0
    for i, t in enumerate(days):
        entrants = set(byl.get(t, ()))
        keep = pool & LD.get(t, set())          # 池内成员当日跌停（仅续池）
        if not entrants and not keep:
            if pk > 0:
                gap += 1
                if gap > TOL:                   # 超容忍才关池
                    prev_pk = float(pk)
                    ep += 1
                    start, pk, decay, pool, gap = t + 1, 0, 0, set(), 0
            else:
                start = t + 1                   # 波前休眠不计入波龄（2026-12-10 修）
            continue
        if not entrants:                        # 纯续池日：波不断但不产状态行
            gap = 0
            continue
        gap = 0
        pk = max(pk, int(n[i]))
        thr = max(1, pk // 10)
        decay = decay + 1 if n[i] <= thr else 0
        pool |= entrants
        POOL[(e, t)] = (ep, frozenset(pool))
        ROW.append((e, t, t - start + 1, pk, n[i] / pk, len(pool), decay, ep, prev_pk))
S = pd.DataFrame(ROW, columns=["entity_id", "tdi", "w_age", "w_peak", "w_ratio",
                               "w_pool", "w_decay", "w_idx", "w_prevpeak"])
print(f"    非空题材日 {len(S):,}")

# ---------- 4) 池内状态面板 ----------
print("[4] 组装池内状态面板 …")
P = pd.DataFrame([(e, t, c) for (e, t), (_, cs) in POOL.items() for c in cs],
                 columns=["entity_id", "tdi", "code"])
P = P.merge(E[["tdi", "code", "ch", "n_boards"]], on=["tdi", "code"], how="left")
P["ch"] = P.ch.fillna(3).astype(int)
print(f"    {len(P):,} 行 | 状态 {P.ch.value_counts().sort_index().to_dict()}")

# ---------- 5) 4×4 转移（右移一格）----------
print("[5] 转移矩阵 W=5 …")
P = P.sort_values(["entity_id", "code", "tdi"])
g = P.groupby(["entity_id", "code"])
P["nx"] = g.ch.shift(-1)
P["nx_tdi"] = g.tdi.shift(-1)
TR = P[P.nx_tdi == P.tdi + 1]
M = np.zeros((D, len(eids), 16))
np.add.at(M, (TR.tdi.to_numpy() - T0, TR.entity_id.map(eidx).to_numpy(),
              TR.ch.to_numpy() * 4 + TR.nx.astype(int).to_numpy()), 1)
cs = np.cumsum(M, axis=0)
roll = cs.copy()
roll[W:] -= cs[:-W]
CNT = np.zeros_like(roll)
CNT[1:] = roll[:-1]                       # ★ 只用 s ∈ [t-W, t-1]
C4 = CNT.reshape(D, len(eids), 4, 4)
RN = C4.sum(-1, keepdims=True)
MAT = (C4 / np.maximum(RN, 1)).reshape(D, len(eids), 16)
di, ej = np.where(C4.sum((2, 3)) > 0)
MS = pd.DataFrame(MAT[di, ej], columns=MCOLS)
MS["entity_id"] = np.array(eids)[ej]
MS["tdi"] = days[di]
print(f"    有矩阵的题材日 {len(MS):,}")

# ---------- 6) 换血 ----------
act = P[P.ch < 3][["entity_id", "tdi", "code"]]
mrg = act.assign(tdi=act.tdi + 1).merge(act, on=["entity_id", "tdi", "code"],
                                        how="left", indicator=True)
ret = mrg.groupby(["entity_id", "tdi"])["_merge"].apply(
    lambda s: float((s == "both").mean())).rename("w_retain").reset_index()
new = [(e, t, len(set(cs) - POOL.get((e, t - 1), (-1, frozenset()))[1]) / max(len(cs), 1))
       for (e, t), (_, cs) in POOL.items()]
tmp = pd.DataFrame(new, columns=["entity_id", "tdi", "w_newshare"])

# ---------- 7) 汇总 ----------
S = S.merge(MS, on=["entity_id", "tdi"], how="left")
S = S.merge(ret, on=["entity_id", "tdi"], how="left")
S = S.merge(tmp, on=["entity_id", "tdi"], how="left")
S[MCOLS] = S[MCOLS].fillna(0.0)
S[["w_retain", "w_newshare"]] = S[["w_retain", "w_newshare"]].fillna(0.0)
S = S[S.tdi >= O0].sort_values(["entity_id", "tdi"]).reset_index(drop=True)

assert not S.duplicated(["entity_id", "tdi"]).any(), "一题材一日一行"
assert S[MCOLS].min().min() >= 0 and S[MCOLS].max().max() <= 1, "概率越界"
RS = S[MCOLS].values.reshape(-1, 4, 4).sum(-1)
assert np.allclose(RS, RS.round()), "每行和必须是 0 或 1"
assert (S.w_age >= 1).all() and (S.w_ratio > 0).all() and (S.w_ratio <= 1).all()
assert S.tdi.between(O0, T1).all()
S.to_parquet(f"{OUT}/theme_state_causal_v2.parquet", index=False)
print(f"\n[ok] theme_state_causal_v2 {len(S):,} 行 × {S.shape[1]} 列")

# ---------- 8) 个股位置（与 v1 同构，episode 起点取 v2 波）----------
print("[6] 个股位置 …")
Q = E[E.tdi >= O0].copy()
Q["entity_id"] = Q.entity_id.astype(int)
Q = Q.merge(S[["entity_id", "tdi", "w_age"]], on=["entity_id", "tdi"], how="left")
Q["start"] = (Q.tdi - Q.w_age + 1).fillna(T1 + 1).astype(int)
mm = mem.copy()
mm["tdi"] = mm.tdi.astype(int)
mm = mm.sort_values("tdi")
Q = pd.merge_asof(Q.sort_values("start"), mm, left_on="start", right_on="tdi",
                  by=["entity_id", "code"], direction="forward",
                  suffixes=("", "_m"))
Q["p_in_pool"] = (Q.tdi_m <= Q.tdi).astype(int)
Q["p_days_in"] = np.where(Q.p_in_pool == 1, Q.tdi - Q.tdi_m, 0)
Q["p_is_new"] = ((Q.p_in_pool == 1) & (Q.p_days_in == 0)).astype(int)
Q["p_lu"] = (Q.ch == 0).astype(int)
Q["p_ld"] = (Q.ch == 1).astype(int)
Q["p_br"] = (Q.ch == 2).astype(int)
Q["p_board"] = Q.n_boards.fillna(0).astype(int)
gmax = (Q[Q.p_lu == 1].groupby(["entity_id", "tdi"]).p_board.max()
        .rename("pbmax").reset_index())
Q = Q.merge(gmax, on=["entity_id", "tdi"], how="left")
Q["p_is_leader"] = ((Q.p_lu == 1) & (Q.p_board == Q.pbmax.fillna(-1))).astype(int)
Q = Q[["code", "tdi", "entity_id", "p_in_pool", "p_days_in", "p_is_new", "p_lu",
       "p_ld", "p_br", "p_board", "p_is_leader"]]
assert not Q.duplicated(["code", "tdi"]).any(), "一股一日（primary 唯一）"
assert (Q.p_days_in >= 0).all()
Q.to_parquet(f"{OUT}/stock_theme_pos_v2.parquet", index=False)
print(f"[ok] stock_theme_pos_v2 {len(Q):,} 行 × {Q.shape[1]} 列")

# ---------- 9) 体检 ----------
print("\n=== theme_state_causal_v2 ===")
print(S[["w_age", "w_peak", "w_ratio", "w_pool", "w_decay", "w_idx",
         "w_prevpeak", "w_retain", "w_newshare"]].describe(
    percentiles=[.1, .5, .9]).round(2).to_string())
