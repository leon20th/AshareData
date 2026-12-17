# -*- coding: utf-8 -*-
"""c1430_features —— 14:30 决策行特征（训练回放与实盘共用同一实现，train/infer 同源）。

滚动窗装配：特征窗 = 完整日行 [T-59..T-1]（收盘口径真值，老表逐位拷贝）+ **1430 行 [T]**（本模块）。
每个自然日的 1430 行 = 「截至 14:30 可得信息」的特征行；历史回放逐日产出，实盘 14:30 现场产出。

口径定案（2026-11-28/29 讨论 + verify_c1430_feats.py 验算，全有实测支撑）：
  1. 伪日K = 当日 m15 前 12 根（0945..1430）聚合：open=首根开盘（==日开盘，C1 实测恒等）、
     high/low=极值、close=1430 收盘、volume/amount=累计。价格放 qfq 空间：
     scale(T) = qfq_preclose(T) / preclose_raw(T)（= row T 的 qfq 因子，除权日自动接平）。
  2. price 7 列改写（high/low/close/量额/turn/pctChg）；open/preclose/price_limit 等沿用完整日行。
     turn = 累计量 / 流通股本(T-1)×100（股本 = vol/turn 推导，取 T-1 前最近有效行；送转日偏差
     已知且 train/infer 同规则）。
  3. tech 15 列：完整 qfq 序列「末位换伪价」的指标值 = 真实递推状态单步外推（与 feature_calc
     金函数严格同义；verify 台对拍 swapped-frame 金函数 HARD 校验）。
  4. m15 32 列：槽 ≤1430 取全史递推值（因果，C2 验算逐位无前视）；槽 1445/1500 = 0。
  5. limit 9 列：m15 判板（1430 收盘 vs limit_price 表，no_limit 恒 0）+ updown 历史推
     consecutive/days/boards（波段规则）；seal 两列 = 0（历史不可重建，定案置零）。
     first/last_limit_min = 触板 bar 结束的自开盘交易分钟（m15 分辨率近似，两侧行同近似）。
  6. 公告塔格 T 置零由消费侧（providers 注入 [key-60, key-1]）处理。
  7. 停牌日（volume<=0）/m15 缺日：1430 行 = 完整日行（价格冻结无泄漏；m15 缺日窗质量门整窗剔除），
     1445/1500 槽仍置 0。
"""
import numpy as np
import pandas as pd

# m15 槽：bar 结束时刻 → 自开盘交易分钟（09:30 起；11:30→13:00 跳过）
SLOT_MIN = {945: 15.0, 1000: 30.0, 1015: 45.0, 1030: 60.0, 1045: 75.0, 1100: 90.0,
            1115: 105.0, 1130: 120.0, 1315: 135.0, 1330: 150.0, 1345: 165.0,
            1400: 180.0, 1415: 195.0, 1430: 210.0, 1445: 225.0, 1500: 240.0}
PM_SLOTS = [945, 1000, 1015, 1030, 1045, 1100, 1115, 1130,
            1315, 1330, 1345, 1400, 1415, 1430]      # ≤1430 的 14 格
ZERO_SLOTS = [1445, 1500]
SLOT_FEATS = ('open', 'high', 'low', 'close', 'volume', 'amount', 'rsi14',
              'kdj_k', 'kdj_d', 'kdj_j')              # 每槽 10 列（与全字段表同构）
TECH15 = ['ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'macd', 'macd_signal', 'macd_hist',
          'rsi14', 'boll_upper', 'boll_mid', 'boll_lower', 'kdj_k', 'kdj_d', 'kdj_j']
# 1430 行 vs 完整日行的差异列（kline 页内、模型 need_cols 交集）：
# price 7 + tech 15 + m15 尾槽 4（1445/1500 × rsi14/kdj_k 置零）= 26 列；
# 其余列（open/preclose/price_limit/…/m15 槽 ≤1430）逐位相同，不进覆盖层。
KLINE_DIFF_COLS = ('high', 'low', 'close', 'volume', 'amount', 'turn', 'pctChg',
                   'ma5', 'ma10', 'ma20', 'ma30', 'ma60', 'macd', 'macd_signal',
                   'macd_hist', 'rsi14', 'boll_upper', 'boll_mid', 'boll_lower',
                   'kdj_k', 'kdj_d', 'kdj_j',
                   'm15_1445_rsi14', 'm15_1445_kdj_k', 'm15_1500_rsi14', 'm15_1500_kdj_k')
C1430_PREFIX = 'c1430_'    # 覆盖层键前缀：c1430_<列> 与原列同形 (total_len,)
EPS_PX = 0.01          # 判板价差容差（低价股比值噪声实测 0.046~0.055，必须用绝对容差）
WAVE_GAP = 3           # 连板波段：相邻涨停间隔 ≤3 个交易日并入同波（days/boards 近似）


# ---------- 金函数同义的递推状态（feature_calc.calculate_* 原样语义） ----------
def ema_real(x, span):
    a = 2.0 / (span + 1)
    out = np.empty(len(x), dtype=float)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def wilder_real(x, w=14):
    """(avg_gain, avg_loss, gain, loss) —— calculate_rsi 的递推状态原样。"""
    delta = np.diff(x)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    n = len(x)
    ag = np.full(n, np.nan)
    al = np.full(n, np.nan)
    if n > w:
        ag[w] = np.mean(gain[:w])
        al[w] = np.mean(loss[:w])
        for i in range(w + 1, n):
            ag[i] = (ag[i - 1] * (w - 1) + gain[i - 1]) / w
            al[i] = (al[i - 1] * (w - 1) + loss[i - 1]) / w
    return ag, al, gain, loss


def kdj_real(h, l, c, n=9, m1=3, m2=3):
    """(k, d) 递推状态 —— calculate_kdj 原样（k[n-1]=d[n-1]=50 播种）。"""
    N = len(c)
    k = np.full(N, np.nan)
    d = np.full(N, np.nan)
    if N < n:
        return k, d
    k[n - 1] = 50.0
    d[n - 1] = 50.0
    hh = np.lib.stride_tricks.sliding_window_view(h, n).max(axis=-1)[1:]
    ll = np.lib.stride_tricks.sliding_window_view(l, n).min(axis=-1)[1:]
    values = np.divide(c[n:] - ll, hh - ll, out=np.full(N-n, 0.5), where=hh != ll) * 100
    for i, rsv in enumerate(values, n):
        k[i] = (m1 - 1) / m1 * k[i - 1] + 1 / m1 * rsv
        d[i] = (m2 - 1) / m2 * d[i - 1] + 1 / m2 * k[i]
    return k, d


def tech_c1430(C, H, L, Pc, Ph, Pl):
    """逐日「完整 qfq 序列末位换伪价」的 tech 15 列 → dict[name] = (N,)。

    数学恒等：指标在位置 i 的值只依赖 ≤i 的状态（MA/BOLL 窗口、MACD/RSI/KDJ 递推），
    换掉第 i 位后 = 真实状态（i-1 处）+ 伪值单步外推。与金函数 swapped-frame 逐位同义。
    """
    C = np.asarray(C, float)
    H = np.asarray(H, float)
    L = np.asarray(L, float)
    Pc = np.asarray(Pc, float)
    Ph = np.asarray(Ph, float)
    Pl = np.asarray(Pl, float)
    N = len(C)
    out = {k: np.full(N, np.nan) for k in TECH15}
    idx = np.arange(N)
    S = np.concatenate([[0.0], np.cumsum(C)])
    Q = np.concatenate([[0.0], np.cumsum(C * C)])
    # ma_w = (Σ real[w-1 根] + 伪 close) / w
    for w in (5, 10, 20, 30, 60):
        ok = idx >= w - 1
        ii = idx[ok]
        lo = np.maximum(ii - w + 1, 0)
        out[f'ma{w}'][ok] = (S[ii] - S[lo] + Pc[ok]) / w
        if w == 20:
            tail = S[ii] - S[lo]
            tail2 = Q[ii] - Q[lo]
            nrm = (tail + Pc[ok]) / 20.0
            var = (tail2 + Pc[ok] ** 2) / 20.0 - nrm ** 2
            std = np.sqrt(np.maximum(var, 0.0))
            out['boll_mid'][ok] = nrm
            out['boll_upper'][ok] = nrm + 2.0 * std
            out['boll_lower'][ok] = nrm - 2.0 * std
    # MACD：真实 ema 状态单步
    a12, a26, a9 = 2 / 13, 2 / 27, 2 / 10
    e12r, e26r = ema_real(C, 12), ema_real(C, 26)
    m_real = e12r - e26r
    sig_real = ema_real(m_real, 9)
    e12p = np.empty(N)
    e26p = np.empty(N)
    e12p[0], e26p[0] = Pc[0], Pc[0]
    e12p[1:] = a12 * Pc[1:] + (1 - a12) * e12r[:-1]
    e26p[1:] = a26 * Pc[1:] + (1 - a26) * e26r[:-1]
    macd_p = e12p - e26p
    sig_p = np.empty(N)
    sig_p[0] = macd_p[0]
    sig_p[1:] = a9 * macd_p[1:] + (1 - a9) * sig_real[:-1]
    out['macd'] = macd_p
    out['macd_signal'] = sig_p
    out['macd_hist'] = macd_p - sig_p
    # RSI：Wilder 状态单步（i==w 为播种位，含伪增益的特殊式）
    w = 14
    ag, al, gain, loss = wilder_real(C, w)
    gp = np.zeros(N)
    lp = np.zeros(N)
    gp[1:] = np.maximum(Pc[1:] - C[:-1], 0.0)
    lp[1:] = np.maximum(C[:-1] - Pc[1:], 0.0)
    agp = np.full(N, np.nan)
    alp = np.full(N, np.nan)
    if N > w:
        agp[w] = (w * ag[w] - gain[w - 1] + gp[w]) / w
        alp[w] = (w * al[w] - loss[w - 1] + lp[w]) / w
        hi = idx > w
        agp[hi] = (ag[idx[hi] - 1] * (w - 1) + gp[hi]) / w
        alp[hi] = (al[idx[hi] - 1] * (w - 1) + lp[hi]) / w
    rs = agp / np.where(alp == 0, 1e-10, alp)
    out['rsi14'] = 100 - 100 / (1 + rs)
    # KDJ：真实 k/d 状态 + 伪 RSV 单步（i==8 播种 50 与价无关）
    n = 9
    kr, dr = kdj_real(H, L, C)
    HH = np.full(N, np.nan)
    LL = np.full(N, np.nan)
    if N > n - 1:
        hv = np.lib.stride_tricks.sliding_window_view(H, n - 1).max(axis=1)  # [i-8..i-1]
        lv = np.lib.stride_tricks.sliding_window_view(L, n - 1).min(axis=1)
        HH[n - 1:] = hv[:N - n + 1]
        LL[n - 1:] = lv[:N - n + 1]
    kp = np.full(N, np.nan)
    dp = np.full(N, np.nan)
    if N > n - 1:
        kp[n - 1] = 50.0
        dp[n - 1] = 50.0
    hi = idx > n - 1
    if hi.any():
        hh = np.maximum(HH[hi], Ph[hi])
        ll = np.minimum(LL[hi], Pl[hi])
        with np.errstate(divide='ignore', invalid='ignore'):
            rsv = np.where(hh != ll, (Pc[hi] - ll) / (hh - ll) * 100, 50.0)
        kp[hi] = (2 / 3) * kr[idx[hi] - 1] + (1 / 3) * rsv
        dp[hi] = (2 / 3) * dr[idx[hi] - 1] + (1 / 3) * kp[hi]
    out['kdj_k'] = kp
    out['kdj_d'] = dp
    out['kdj_j'] = 3 * kp - 2 * dp
    return out


# ---------- 伪日K / limit / turn 辅助 ----------
def pseudo_bar(day_m15):
    """当日 ≤14:30 的分钟线聚合；至少 12 根且必须包含 14:30 bar。"""
    h = day_m15[day_m15['time'] <= 1430]
    if len(h) < 12 or not (h['time'] == 1430).any():
        return None
    return (float(h['open'].iloc[0]), float(h['high'].max()), float(h['low'].min()),
            float(h['close'].iloc[-1]), float(h['volume'].sum()), float(h['amount'].sum()))


def limit_state(pc_raw, lim):
    """14:30 判板：lim = (up, down, no_limit)。→ (is_limit_up ∈ {1,-1,0})。"""
    up, dn, no_lim = lim
    if no_lim:
        return 0
    if abs(pc_raw - up) < EPS_PX:
        return 1
    if abs(pc_raw - dn) < EPS_PX:
        return -1
    return 0


def limit_path(day_m15, lim):
    """m15 bar 触板路径 → (first_min, last_min, open_count)（自开盘交易分钟；未触板 = (0,0,0)）。"""
    up, dn, no_lim = lim
    if no_lim:
        return 0.0, 0.0, 0
    h12 = day_m15[day_m15['time'] <= 1430]
    up_touch = (h12['high'].to_numpy(float) >= up - EPS_PX)
    dn_touch = (h12['low'].to_numpy(float) <= dn + EPS_PX)
    mins = np.array([SLOT_MIN[int(t)] for t in h12['time']])
    if not (up_touch.any() or dn_touch.any()):
        return 0.0, 0.0, 0
    touch = up_touch | dn_touch
    first, last = float(mins[touch].min()), float(mins[touch].max())
    sealed = np.array([abs(float(c) - up) < EPS_PX or abs(float(c) - dn) < EPS_PX
                       for c in h12['close']])
    open_count = int(((sealed[:-1]) & (~sealed[1:])).sum()) if len(sealed) > 1 else 0
    return first, last, open_count


def wave_stats(limit_days_tdi, tdi, gap=WAVE_GAP, cap=30):
    """连板波段近似：自 T 向后并入间隔 ≤gap 交易日的涨停日 → (days, boards)。"""
    past = sorted(set(d for d in limit_days_tdi if d <= tdi and tdi - d <= cap))
    if not past:
        return 1, 1
    past.sort()
    wave = [past[-1]]
    for d in reversed(past[:-1]):
        if wave[-1] - d - 1 <= gap:
            wave.append(d)
        else:
            break
    boards = len(wave)
    days = tdi - wave[-1] + 1
    return int(days), int(boards)


# ---------- 主入口：整票 1430 行表 ----------
def build_c1430_frame(df_full, raw_df, qfq_df, m15_df, lim_map, updown_df):
    """完整日表（新算）+ raw/qfq/m15/limit/updown 历史 → (df_1430, ud_rows)。

    df_1430：与 df_full 同列同日期（逐列覆盖 14:30 口径值）；
    ud_rows：伪涨停键表行（is_limit_up!=0 才出行，与问财真值同稀疏语义）；
    valid：(N,) bool，各行是否成功算出伪值（停牌/m15 缺日 False）；
    st：(N,) float，逐行 is_limit_up（0=否），market_c1430 涨跌停家数聚合用。
    scale(i) = qfq_preclose(i)/pre_raw(i) = qfq_close(i-1)/pre_raw(i)（= row i 的 qfq 因子，
    两式数学恒等；实盘侧用后者（存表 qfq_close(T-1) + 当日 pre_raw）⇒ train/infer 同源）。
    """
    df = df_full.reset_index(drop=True)
    nd = [str(x).replace('-', '') for x in df['date']]

    def _idx(frame):
        f = frame.copy()
        f['d'] = f['date'].astype(str).str.replace('-', '')
        return f.drop_duplicates('d', keep='last').set_index('d')

    raw_i, qfq_i = _idx(raw_df), _idx(qfq_df)
    C = qfq_i.loc[nd, 'close'].to_numpy(float)
    H = qfq_i.loc[nd, 'high'].to_numpy(float)
    L = qfq_i.loc[nd, 'low'].to_numpy(float)
    qpre = qfq_i.loc[nd, 'preclose'].to_numpy(float)
    pre_raw = raw_i.loc[nd, 'preclose'].to_numpy(float)
    vol_raw = raw_i.loc[nd, 'volume'].to_numpy(float)
    amt_raw = raw_i.loc[nd, 'amount'].to_numpy(float)
    turn_raw = raw_i.loc[nd, 'turn'].to_numpy(float)
    pct_raw = raw_i.loc[nd, 'pctChg'].to_numpy(float)
    trade = raw_i.loc[nd, 'tradestatus'].to_numpy(float) \
        if 'tradestatus' in raw_i.columns else np.ones(len(nd))

    N = len(nd)
    Pc, Ph, Pl = C.copy(), H.copy(), L.copy()
    pvol, pamt, ppct, pturn = vol_raw.copy(), amt_raw.copy(), pct_raw.copy(), turn_raw.copy()

    # 流通股本（vol/turn 推导，逐日 as-of 前值；送转日偏差 train/infer 同规则）
    with np.errstate(divide='ignore', invalid='ignore'):
        fs = np.where((turn_raw > 0) & (vol_raw > 0), vol_raw * 100.0 / turn_raw, np.nan)
    float_share = np.empty(N)
    last = np.nan
    for i in range(N):
        if np.isfinite(fs[i]):
            last = fs[i]
        float_share[i] = last

    # Sort once. Reduce contiguous days in equal-length batches, retaining the
    # original per-day NumPy summation order and the partial-day acceptance rule.
    bars = m15_df.loc[m15_df['time'] <= 1430].copy()
    bars['_day'] = bars['date'].astype(str).str.replace('-', '')
    bars.sort_values(['_day', 'time'], inplace=True)
    by_day = {}
    if len(bars):
        dates = bars['_day'].to_numpy()
        starts = np.r_[0, np.flatnonzero(dates[1:] != dates[:-1]) + 1]
        sizes = np.diff(np.r_[starts, len(bars)])
        ends = starts + sizes - 1
        good = (sizes >= 12) & (bars.time.to_numpy()[ends] == 1430)
        for width in np.unique(sizes[good]):
            lo = starts[good & (sizes == width)]
            ix = lo[:, None] + np.arange(width)
            highs = np.nanmax(bars.high.to_numpy()[ix], axis=1)
            lows = np.nanmin(bars.low.to_numpy()[ix], axis=1)
            closes = bars.close.to_numpy()[lo + width - 1]
            volume = np.nansum(bars.volume.to_numpy()[ix], axis=1)
            amount = np.nansum(bars.amount.to_numpy()[ix], axis=1)
            for start, h, l, close, vol, amt in zip(lo, highs, lows, closes, volume, amount):
                by_day[dates[start]] = (slice(start, start + width), h, l, close, vol, amt)
    prev_by_tdi = ({int(r.trade_date_idx): r for r in updown_df.itertuples()}
                   if updown_df is not None else {})
    up_tdi = sorted(int(r.trade_date_idx) for r in updown_df.itertuples()
                    if int(r.is_limit_up) == 1) if updown_df is not None else []
    dn_tdi = sorted(int(r.trade_date_idx) for r in updown_df.itertuples()
                    if int(r.is_limit_up) == -1) if updown_df is not None else []
    code_idx = float(df['code_idx'].iloc[0])

    ud_rows = []
    valid = np.zeros(N, dtype=bool)
    st_arr = np.zeros(N)
    for i, d in enumerate(nd):
        if trade[i] <= 0 or not (vol_raw[i] > 0):
            continue                                   # 停牌：价格冻结无泄漏，原值保留
        bar = by_day.get(d)
        lim = lim_map.get(d)
        if bar is None or lim is None:
            continue                                   # m15 缺日：窗质量门整窗剔除，原值保留
        day_slice, h, l, c, v, a = bar
        valid[i] = True
        scale = qpre[i] / pre_raw[i] if pre_raw[i] > 0 else 1.0
        Pc[i], Ph[i], Pl[i] = c * scale, h * scale, l * scale
        pvol[i], pamt[i] = v, a
        ppct[i] = (c / pre_raw[i] - 1) * 100 if pre_raw[i] > 0 else pct_raw[i]
        pturn[i] = v / float_share[i - 1] * 100 if i > 0 and float_share[i - 1] > 0 \
            else turn_raw[i]
        st = limit_state(c, lim)
        st_arr[i] = st
        if st != 0:
            first, last_m, oc = limit_path(bars.iloc[day_slice], lim)
            tdi = int(df['trade_date_idx'].iloc[i])
            prev = prev_by_tdi.get(int(df['trade_date_idx'].iloc[i - 1])) if i > 0 else None
            streak = (int(prev.consecutive_days)
                      if prev is not None and int(prev.is_limit_up) == st else 0) + 1
            days, boards = wave_stats((up_tdi if st == 1 else dn_tdi) + [tdi], tdi)
            ud_rows.append({'trade_date_idx': tdi, 'code_idx': code_idx,
                            'is_limit_up': st, 'first_limit_min': first,
                            'last_limit_min': last_m, 'consecutive_days': streak,
                            'seal_volume_wan': 0.0, 'seal_value_wan': 0.0,
                            'seal_pct': 0.0, 'seal_flow_pct': 0.0,
                            'open_count': oc, 'days': days, 'boards': boards})

    tech = tech_c1430(C, H, L, Pc, Ph, Pl)
    df['high'], df['low'], df['close'] = Ph, Pl, Pc
    df['volume'], df['amount'] = pvol, pamt
    df['pctChg'], df['turn'] = ppct, pturn
    for k in TECH15:
        if k in df.columns:
            df[k] = tech[k]
    for s in ZERO_SLOTS:                                # 1430 行的 1445/1500 槽永远 0（全行统一）
        for f in SLOT_FEATS:
            col = f'm15_{s:04d}_{f}'
            if col in df.columns:
                df[col] = 0.0
    return df, pd.DataFrame(ud_rows), valid, st_arr
