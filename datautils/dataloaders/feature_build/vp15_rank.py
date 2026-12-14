#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# vp15_rank —— 15 日量价积分截面排名（vp15 特征族，2026-12-11 用户定；2026-12-12 改笔/波形）。
#
# 龙头度 = 滚动 15 日 (Σ∫上行 − Σ∫下行)          ← 笔/波形分段积分（2026-12-12 用户定，治换基伪影）
#   笔   = ZigZag 转折点（阈值 ZT=3%，碎笔敏感性低：0.5~3% 平滑度几乎不变）
#   段   = 相邻转折点；基点=段起点（转折点：上行段基=谷、下行段基=峰），段内固定不滑
#   ∫段  = Σ (close_i/段基 − 1) × turn10_i         （close=连乘真实 K 线 G；上行→正、下行→负）
#   龙头 = 滚动 Σ signed = Σ∫上 − Σ∫下            （Σ∫下 取正=跌幅面积）
# 治病根：旧「基点=滑动单日(t-15)」每天贡献随 t 滑动而变 → 单日峰谷成基点即跳（688820 09-21 尖坑）；
#   笔基点=转折点、段内固定 → 每日贡献定值 → 滚动和自然平滑（|Δ| 34→2）。基点=段内最低点会超加权下行段，已否。
# 口径：连乘复原真实 K 线（涨幅不能相加），积分 Σ 价格×人气（turn10=10 日累计换手率%）。
#   换手率=人气（一字/秒板零换手自动低分=天然去庄家）；封单/龙头度仍否决。
#   （v0 加法近似/v1 系列/v2 滑动基已弃用，记录见 vp15_model_integration_campaign_20261211）
# 排名特征：vp15_rank = 当日截面分位（0..1，越大越前，按 vp15_score=龙头度排）；is_new / is_st 记 0。
#   is_new = 上市 <60 交易日 或 >30 交易日断档重开前 5 日；is_st = 当日 ST 标记。
# 产物：built_data/misc/vp15_rank.parquet + loader 键表 'vp15'（vp15_score/vp15_rank；up/down 仅图表用）。
#   列：date,code,trade_date_idx,code_idx,vp15_score(龙头度),vp15_rank,vp15_up(Σ∫上),vp15_down(Σ∫下)。
# 全量重算（逐股 ZigZag，~1 分钟）；一键查询单日排名见 __main__。
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import polars as pl

if __package__ in (None, ''):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))))))

from AshareData.paths import BUILT_DATA_DIR  # noqa: E402
from AshareData.utils.exchanges_utils import a_open, stock_utils  # noqa: E402
from AshareData.datautils.dataloaders.feature_build.loader_tables import (  # noqa: E402
    save_key_table)

KL_DIR = '/home/leon/TradingMan/AshareData/dataset/kline_data/daily_kline_ts'
OUT_PQ = f'{BUILT_DATA_DIR}/misc/vp15_rank.parquet'
OUT_PQ_1430 = f'{BUILT_DATA_DIR}/misc/vp15_rank_1430.parquet'   # 盘中 14:30 口径（今日行=kline_1430 尾行快照）
W, WT = 15, 10            # 滚动窗 15 交易日 / 10 日累计换手率
ZT = 0.03                 # ZigZag 笔阈值（碎笔敏感性低，见头注）
NEW_DAYS = 60             # is_new：上市 <60 交易日


def _roll(X, w):
    s = np.cumsum(X)
    out = s.copy()
    out[w:] = s[w:] - s[:-w]
    return out


def _zigzag(G, thresh):
    """笔（ZigZag 转折点）：G=价格指数；返回 [(idx, '峰'/'谷')]，段=相邻转折点。"""
    piv = []
    dr = 0
    ei, ep = 0, G[0]
    for i in range(1, len(G)):
        g = G[i]
        if dr >= 0:
            if g > ep:
                ep, ei = g, i
            elif g < ep * (1 - thresh):
                piv.append((ei, '峰'))
                dr = -1
                ep, ei = g, i
        if dr <= 0:
            if g < ep:
                ep, ei = g, i
            elif g > ep * (1 + thresh):
                piv.append((ei, '谷'))
                dr = 1
                ep, ei = g, i
    piv.append((ei, '峰' if dr >= 0 else '谷'))
    return piv


def _seg_base(G, piv):
    """每段基点=段起点（转折点），sign=+1 上行(起点谷)/-1 下行(起点峰)。段内固定不滑。"""
    n = len(G)
    base = np.empty(n)
    sign = np.empty(n)
    i0f = piv[0][0]                       # 首转折点前的早期日：基点=G[0]
    base[:i0f] = G[0]
    sign[:i0f] = 1 if piv[0][1] == '峰' else -1
    for a in range(len(piv) - 1):
        i0, t0 = piv[a]
        i1, _ = piv[a + 1]
        s = 1 if t0 == '谷' else -1
        base[i0:i1 + 1] = G[i0]
        sign[i0:i1 + 1] = s
    i0, t0 = piv[-1]
    base[i0:] = G[i0]
    sign[i0:] = 1 if t0 == '谷' else -1
    return base, sign


def _intraday_panel(after_tdi: int) -> pd.DataFrame:
    """kline_1430 页尾行（tdi > after_tdi）→ date/code/t/turn/pctChg/isST 面板。

    盘中 14:30 行：close/pctChg/turn/isST 均为 14:30 口径（update_c1430 尾行同步），
    拼进日线面板尾部后按同一 ZigZag/排名口径出「今日」行（c1430 适配，2026-12-14）。"""
    root = f'{BUILT_DATA_DIR}/loader_npy_c1430/kline_1430'
    cols = json.load(open(f'{root}/columns.json'))['cols']
    ix = [cols.index(c) for c in ('trade_date_idx', 'turn', 'pctChg', 'isST')]
    d2s = a_open.trade_date_list
    rows = []
    for code in sorted(os.listdir(root)):
        d = f'{root}/{code}'
        if not os.path.isdir(d):
            continue
        parts = sorted(glob.glob(f'{d}/part_*.npy'))
        if not parts:
            continue
        a = np.load(parts[-1], mmap_mode='r')
        for tdi, turn, pct, st in np.asarray(a[-3:][:, ix], dtype=np.float64):
            if int(tdi) > after_tdi:
                rows.append((d2s[int(tdi)], code.split('.', 1)[-1], int(tdi),
                             turn, pct, st))
    return pd.DataFrame(rows, columns=['date', 'code', 't', 'turn', 'pctChg', 'isST'])


def build(intraday: bool = False) -> pd.DataFrame:
    """全量重算 vp15 排名面板。intraday=True = 盘中 14:30 口径（2026-12-14 适配）：
    日线面板尾部拼 kline_1430 尾行（今日 14:30 行情），产物→vp15_rank_1430.parquet
    （不碰日线表/键表，供 Lushan c1430 列与盘中口径使用）。"""
    # ---------- 1) 全市场面板 ----------
    files = sorted(glob.glob(f'{KL_DIR}/*.csv'))
    pre = {os.path.basename(f).split('.')[1]: os.path.basename(f).split('.')[0] + '.'
           for f in files}
    K = (pl.scan_csv(files, schema_overrides={'date': pl.Utf8, 'code': pl.Utf8},
                     extra_columns='ignore')
         .select(['date', 'code', 'turn', 'pctChg', 'isST'])
         .collect().to_pandas())
    K['date'] = K.date.str.replace('-', '')
    K['code'] = K.code.str[-6:]
    K['t'] = K.date.map({d: i for i, d in enumerate(a_open.trade_date_list)})
    if intraday:
        extra = _intraday_panel(int(K.t.dropna().max()))
        extra = extra[extra.code.isin(pre)]      # 无日线史/无前缀映射的票不掺
        if extra.empty:                          # 非盘中窗口/链未产今日行 → 不重写旧表
            print('[vp15-1430] kline_1430 无新于日线的行，跳过')
            return pd.DataFrame()
        K = pd.concat([K, extra], ignore_index=True)
    K = K.dropna(subset=['t']).drop_duplicates(['code', 't'])
    K['t'] = K.t.astype(int)
    K['full'] = K.code.map(pre) + K.code
    K['r'] = pd.to_numeric(K.pctChg, errors='coerce').fillna(0.0) / 100.0
    K['turn'] = pd.to_numeric(K.turn, errors='coerce').fillna(0.0)

    # ---------- 2) is_new / is_st → 0 ----------
    K = K.sort_values(['code', 't']).reset_index(drop=True)
    st = K.isST.fillna(0) > 0
    seq = K.groupby('code').cumcount()
    gap = K.groupby('code').t.diff()
    rid = (gap > 30).groupby(K.code).cumsum()
    pos2 = K.groupby([K.code, rid]).cumcount()
    K['zero'] = (st.to_numpy() | (seq < NEW_DAYS).to_numpy()
                 | ((rid > 0) & (pos2 < 5)).to_numpy())

    # ---------- 3) 逐股：ZigZag 笔 + 段基点分段积分 ----------
    codes = np.sort(K.code.unique())
    cpos = {c: i for i, c in enumerate(codes)}
    ts = np.arange(int(K.t.min()), int(K.t.max()) + 1)
    tpos = {t: i for i, t in enumerate(ts)}
    NET = np.zeros((len(ts), len(codes)), np.float32)      # 龙头度 = Σ∫上−Σ∫下
    UP = np.zeros_like(NET)                                # Σ∫上
    DN = np.zeros_like(NET)                                # Σ∫下（正=跌幅）
    P = np.zeros((len(ts), len(codes)), bool)
    Z = np.zeros_like(P)
    K['ri'] = K.t.map(tpos).to_numpy(int)
    K['ci'] = K.code.map(cpos).to_numpy(int)

    for code, g in K.groupby('code', sort=False):
        g = g.sort_values('t')
        ri = g.ri.to_numpy(int)
        ci = int(g.ci.iloc[0])
        G = np.cumprod(1.0 + g.r.to_numpy(np.float64))     # 价格指数（连乘真实 K 线）
        T10 = _roll(g.turn.to_numpy(np.float64), WT)       # 10 日累计换手
        piv = _zigzag(G, ZT)                               # 笔（转折点）
        base, sign = _seg_base(G, piv)                     # 基点=段起点（段内固定）
        d = (G / base - 1.0) * T10                         # 每日贡献（上行正/下行负）
        up_c = np.where(sign > 0, d, 0.0)
        dn_c = np.where(sign < 0, -d, 0.0)                 # 下行取正=跌幅面积
        NET[ri, ci] = _roll(d, W)
        UP[ri, ci] = _roll(up_c, W)
        DN[ri, ci] = _roll(dn_c, W)
        P[ri, ci] = True
        Z[ri, ci] = g.zero.to_numpy(bool)
    NET[Z | ~P] = 0.0
    UP[Z | ~P] = 0.0
    DN[Z | ~P] = 0.0

    # ---------- 4) 每日截面排名（按龙头度 NET） ----------
    R = np.zeros_like(NET)
    for i in range(len(ts)):
        idx = np.where(P[i] & ~Z[i])[0]      # is_new/is_st 记 0 不参排
        if not len(idx):
            continue
        order = np.argsort(-NET[i, idx])
        ranks = np.empty(len(idx), np.int32)
        ranks[order] = np.arange(1, len(idx) + 1)
        R[i, idx] = (len(idx) - ranks + 1) / len(idx)

    # ---------- 5) 产物 ----------
    ri_all = K.ri.to_numpy(int)
    ci_all = K.ci.to_numpy(int)
    out = pd.DataFrame({
        'date': K.date, 'code': K.code,
        'trade_date_idx': K.t.astype('int64'),
        'code_idx': K.code.map(lambda c: int(stock_utils.get_code_idx(pre[c] + c))).astype('int64'),
        'vp15_score': NET[ri_all, ci_all].astype(np.float32),
        'vp15_rank': R[ri_all, ci_all].astype(np.float32),
        'vp15_up': UP[ri_all, ci_all].astype(np.float32),
        'vp15_down': DN[ri_all, ci_all].astype(np.float32),
    }).sort_values(['trade_date_idx', 'code_idx']).reset_index(drop=True)
    if intraday:
        out.to_parquet(OUT_PQ_1430, index=False)
        print(f'[vp15-1430] {len(out):,} 行 → vp15_rank_1430.parquet'
              f'（今日行=14:30 快照，最新 {out.date.max()}）')
        return out
    out.to_parquet(OUT_PQ, index=False)
    n = save_key_table('vp15', out, ['vp15_score', 'vp15_rank'], 0.0,
                       source='vp15_rank(20261212)')
    nz = int((out.vp15_rank > 0).sum())
    print(f'[vp15] {len(out):,} 行 → vp15_rank.parquet + 键表 vp15（{n:,} 行，'
          f'计分 {nz:,}，0 值 {len(out) - nz:,} = is_new/is_st/停牌无行）')
    return out


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'query':       # 单日 top N：query 20261210 20
        d = sys.argv[2]
        t = a_open.get_trade_date_idx(d)
        df = pd.read_parquet(OUT_PQ)
        day = df[(df.trade_date_idx == t) & (df.vp15_rank > 0)].sort_values(
            'vp15_rank', ascending=False)
        names = json.load(open('/home/leon/TradingMan/AshareData/utils/exchanges_meta/stock_code_to_name.json'))
        n6 = {k.split('.')[1]: v for k, v in names.items()}
        for _, r in day.head(int(sys.argv[3]) if len(sys.argv) > 3 else 20).iterrows():
            print(f"{r.vp15_rank:.4f}  {n6.get(r.code, r.code)}({r.code})  "
                  f"score={r.vp15_score:.0f} up={r.vp15_up:.0f} down={r.vp15_down:.0f}")
    else:
        build()
