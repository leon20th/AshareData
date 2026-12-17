import functools
import glob
import os
import numpy as np
import pandas as pd
from AshareData.paths import (BASE_FEATURE_DIR, DAILY_KLINE_TS_DIR,
                              DAILY_KLINE_V2_DIR, M15_KLINE_TS_DIR)
from AshareData.datautils.dataloaders.feature_build.feature_utils import *
from AshareData.utils.exchanges_utils.a_open import get_trade_date_list
from AshareData.datautils.dataloaders.feature_build.model_ready import (
    PAGE_SIZE, part_glob, full_cols)

# daily 读口随管线（环境变量 ASHARE_DAILY_SOURCE：tushare 默认 / mix；update_all --daily 或
# build_all_feature --daily-source 设置）：tushare→daily_kline_ts+kline_ts_reader；
# mix→daily_kline_v2+kline_v2_reader（读时复权同构）。m15 两管线共用 m15_kline_ts。
KLINE_DIRS = {
    'daily': DAILY_KLINE_TS_DIR,
    'm15':   M15_KLINE_TS_DIR,
}


@functools.lru_cache(maxsize=1)
def _daily_reader():
    """按 ASHARE_DAILY_SOURCE 返回 read_daily 并同步 KLINE_DIRS['daily']（首次读数时判定）。"""
    if os.environ.get('ASHARE_DAILY_SOURCE', 'tushare') == 'mix':
        from AshareData.utils.kline_data_utils.kline_v2_reader import read_daily
        KLINE_DIRS['daily'] = DAILY_KLINE_V2_DIR
        return read_daily
    from AshareData.utils.kline_data_utils.kline_ts_reader import read_daily
    KLINE_DIRS['daily'] = DAILY_KLINE_TS_DIR
    return read_daily
FeatDIR = BASE_FEATURE_DIR
_PRICE_COLS = ('open', 'high', 'low', 'close', 'preclose')

# 固定 parquet schema：所有数值列统一为 float64，避免 NaN 导致 int/float 不一致
PARQUET_NUM_SCHEMA = {
    'volume': 'float64', 'tradestatus': 'float64', 'isST': 'float64',
    'trade_date_idx': 'float64', 'code_idx': 'float64', 'isNew': 'float64',
}

def read_kline(kline_type='daily', code=None, end_date=None, **kwargs):
    """读取 kline。daily=读时复权（随 ASHARE_DAILY_SOURCE 管线；默认 qfq，价格列随除权连续；usecols 不含价格列时直读原值加速）；
    m15=直读目录 CSV（kwargs 透传给 read_csv）。指定 code 读单只，否则读全目录。end_date 截断到该日期。"""
    if kline_type == 'daily':
        _daily_reader()                     # 首用同步读口与 KLINE_DIRS['daily']
    usecols = kwargs.get('usecols')
    need_price = not usecols or any(c in usecols for c in _PRICE_COLS)

    def _read(code_):
        if kline_type == 'daily':
            df = _daily_reader()(code_, 'qfq' if need_price else 'raw')
            return df[[c for c in usecols if c in df.columns]] if usecols else df
        df = pd.read_csv(f'{KLINE_DIRS[kline_type]}/{code_}.csv', **kwargs)
        # 上游脏数据：time 列可能是 YYYYMMDDHHMMSS 格式（如 20260624094500000），修正为 HHMM
        time_str = df['time'].astype(str)
        bad = time_str.str.len() > 4
        if bad.any():
            df.loc[bad, 'time'] = time_str[bad].str[8:12].astype(int)
        return df

    def _prep(df):
        df['date'] = df['date'].str.replace('-', '')
        if end_date:
            df = df[df.date <= end_date]
        dedup_cols = ['date', 'code'] if kline_type == 'daily' else ['date', 'code', 'time']
        return df.drop_duplicates(dedup_cols, keep='last')

    if code:
        return _prep(_read(code))
    d = KLINE_DIRS[kline_type]
    files = [f for f in sorted(os.listdir(d)) if f.endswith('.csv') and not f.startswith('_')]
    return pd.concat(_prep(_read(f[:-4])) for f in files)

def build_daily_kline_feature(code, data, latest_date=None):
    """计算 daily kline 特征。latest_date 之后的行才算新数据，内部自动留100行lookback给指标热身。"""
    if latest_date is not None:
        calc_mask = data['date'].values > latest_date
        if not calc_mask.any():
            return data.iloc[0:0]
        calc_start = int(np.argmax(calc_mask))
        lookback = 100
        win_start = max(0, calc_start - lookback)
    else:
        calc_start = 0
        win_start = 0

    window = data.iloc[win_start:].copy()
    close = window['close'].values.astype(float).reshape(-1, 1)

    # 索引特征
    window['trade_date_idx'] = get_trade_date_idx(window['date'].tolist())
    window['code_idx'] = get_code_idx([code])[0]
    window['isNew'] = isNew(window['trade_date_idx'].values.tolist())
    window['price_limit'] = get_code_price_limit(
        [code] * len(window), window['isST'].values.astype(int).tolist(), window['isNew'].tolist(),
        window['date'].tolist(),
    )

    # MA
    for w in [5, 10, 20, 30, 60]:
        window[f'ma{w}'] = calculate_moving_average(close, w)[:, 0]

    # MACD
    macd, signal, hist = calculate_macd(close)
    window['macd'] = macd[:, 0]
    window['macd_signal'] = signal[:, 0]
    window['macd_hist'] = hist[:, 0]

    # RSI
    window['rsi14'] = calculate_rsi(close, 14)[:, 0]

    # Bollinger
    upper, mid, lower = calculate_bollinger_bands(close, 20, 2)
    window['boll_upper'] = upper[:, 0]
    window['boll_mid'] = mid[:, 0]
    window['boll_lower'] = lower[:, 0]

    # KDJ
    high = window['high'].values.astype(float).reshape(-1, 1)
    low = window['low'].values.astype(float).reshape(-1, 1)
    k, d, j = calculate_kdj(high, low, close)
    window['kdj_k'] = k[:, 0]
    window['kdj_d'] = d[:, 0]
    window['kdj_j'] = j[:, 0]

    # 只返回 latest_date 之后的行
    if latest_date is not None:
        return window.iloc[calc_start - win_start:]
    return window


def _fill_suspended_m15(m15, daily_raw):
    """停牌日补合成 m15 bar：OHLC = 停牌价、量额 = 0（2026-11-05 恢复老口径）。

    老 pipeline（RegimeFramework feature_pipeline）对停牌日就是这么做的：停牌日应被
    视为「完整的 m15 一天」，而不是让整窗变成 NaN（NaN 会让窗口质量门把该票从随后
    61 个交易日的样本里整段剔除）。

    价格口径：日线是 qfq（复权后），m15 是原始价 —— 直接搬日线 OHLC 会在有分红除权
    的历史段注入一次比例跳变。故停牌价取**m15 原始价空间**里该日之前的最后一根
    close（停牌日价格本来就是冻结的，二者等价）。
    """
    if daily_raw is None or daily_raw.empty or m15.empty:
        return m15
    vol = pd.to_numeric(daily_raw['volume'], errors='coerce')
    susp = daily_raw['date'].astype(str)[(vol.isna() | (vol <= 0)).to_numpy()]
    have = set(m15['date'].astype(str))
    first = str(m15['date'].astype(str).iloc[0])
    susp = [d for d in susp.tolist() if d > first and d not in have]
    if not susp:
        return m15
    px = m15[['date', 'close']].copy()
    px['date'] = px['date'].astype(str)
    px = px.sort_values('date').groupby('date')['close'].last()
    hist = px.to_dict()
    susp = set(susp)
    times = [945, 1000, 1015, 1030, 1045, 1100, 1115, 1130,
             1315, 1330, 1345, 1400, 1415, 1430, 1445, 1500]
    rows, cur = [], None
    for d in sorted(set(hist) | susp):          # 按日推进，停牌日沿用前一日收盘价
        if d in hist:
            cur = hist[d]
            continue
        if cur is None:
            continue
        rows += [{'date': d, 'time': t, 'code': m15['code'].iloc[0],
                  'open': cur, 'high': cur, 'low': cur, 'close': cur,
                  'volume': 0.0, 'amount': 0.0} for t in times]
    if not rows:
        return m15
    return (pd.concat([m15, pd.DataFrame(rows)], ignore_index=True)
            .sort_values(['date', 'time'], kind='stable').reset_index(drop=True))


def build_m15_kline_feature(code, data, latest_date=None):
    """计算 m15 kline 特征。latest_date 之后的行才算新数据，内部留100行lookback。"""
    if latest_date is not None:
        calc_mask = data['date'].values > latest_date
        if not calc_mask.any():
            return data.iloc[0:0]
        calc_start = int(np.argmax(calc_mask))
        lookback = 100
        win_start = max(0, calc_start - lookback)
    else:
        calc_start = 0
        win_start = 0

    window = data.iloc[win_start:].copy()
    close = window['close'].values.astype(float).reshape(-1, 1)
    window['rsi14'] = calculate_rsi(close, 14)[:, 0]
    high = window['high'].values.astype(float).reshape(-1, 1)
    low = window['low'].values.astype(float).reshape(-1, 1)
    k, d, j = calculate_kdj(high, low, close)
    window['kdj_k'] = k[:, 0]
    window['kdj_d'] = d[:, 0]
    window['kdj_j'] = j[:, 0]

    if latest_date is not None:
        return window.iloc[calc_start - win_start:]
    return window


def _load_anchor(code):
    """分页 npy → (old_df, pq_max_date)：全字段历史 + date/code 派生列（date 由日历还原）。"""
    parts = sorted(glob.glob(part_glob(code)))
    if not parts:
        return None, None
    cols = full_cols()
    x = np.concatenate([np.load(p, mmap_mode="r", allow_pickle=False) for p in parts])
    old_df = pd.DataFrame(x, columns=cols)
    if len(old_df):
        cal = np.asarray([int(d) for d in get_trade_date_list()], dtype=np.int64)
        old_df["date"] = cal[old_df["trade_date_idx"].to_numpy(np.int64)].astype(str)
        old_df["code"] = str(code)
        return old_df, old_df["date"].max()
    return old_df, None


def build_merged_feature(code, rebuild=False, *, frames=None):
    """合并 daily + m15 为单个 DataFrame，每天一行，m15 flatten 到列。支持增量更新。

    返回 (df, force_full)：df=None 无数据；force_full=True 表示该票历史需全页重写
    （复权锚点漂移：除权/口径修订使旧历史整体缩放，只重写尾页会在新旧锚点之间留
    假涨跌接缝——除权日实测 −1.7% 假跳变）。
    """
    # 读分页历史，取 pq_max_date 作为增量起点（历史行不可变，新行纯追加）
    old_df, pq_max_date = (None, None) if rebuild else _load_anchor(code)

    # 读取全量 kline，feature 函数根据 pq_max_date 内部算窗口
    daily_raw = frames[0] if frames is not None else read_kline('daily', code)
    if daily_raw.empty:
        return old_df, bool(rebuild)
    force = bool(rebuild)
    # 源表补到的历史日期也必须回补，不能只看 max(date)。盘中尾行可能已领先
    # 日线源一天；只追加会永久跳过后来补齐的昨日行。
    if old_df is not None and len(old_df):
        missing = daily_raw.loc[
            (daily_raw['date'] <= pq_max_date)
            & ~daily_raw['date'].isin(old_df['date']), 'date']
        if len(missing):
            keep = old_df['date'] < missing.min()
            # 缺口进入封存页时必须重写，否则插入行会改变后续分页偏移。
            force = force or int(keep.sum()) < ((len(old_df) - 1) // PAGE_SIZE) * PAGE_SIZE
            old_df = old_df.loc[keep]
            pq_max_date = old_df['date'].max() if len(old_df) else None
    # 尾行修正（2026-12-03 盘中临时行）：存储尾行与源表同日行不一致（盘中 1430
    # 临时行被真实日行替换 / 供应商修订）⇒ 丢尾行回锚一行、仅重算该行；
    # 一致时零影响（逐位不变）。对比列与漂移检测同风格（float64 精确对比）。
    if old_df is not None and len(old_df):
        # 尾行完整性判据（2026-12-07「标记」）：尾行 m15 槽有非有限值 ⇒ 该行建自
        # 盘中部分数据（如缺 15:00 bar）⇒ 丢尾行回锚重算；m15 源补齐后自愈。
        _m15c = [c for c in old_df.columns if str(c).startswith('m15_')]
        _dirty = bool(_m15c) and not bool(np.isfinite(
            old_df.iloc[-1][_m15c].to_numpy(np.float64)).all())
        _tail_date = str(old_df['date'].iloc[-1])
        _src = daily_raw[daily_raw['date'].astype(str) == _tail_date]
        if len(_src):
            _cols = [c for c in ('open', 'high', 'low', 'close', 'volume', 'amount')
                     if c in old_df.columns and c in daily_raw.columns]
            _a = old_df.iloc[-1][_cols].to_numpy(np.float64)
            _b = _src.iloc[-1][_cols].to_numpy(np.float64)
            if not np.allclose(_a, _b, rtol=0, atol=1e-6, equal_nan=True):
                _dirty = True
        # 日线源尚无同日行时不能丢弃盘中快照；否则下一交易日注入后会跳过它。
        if _dirty and len(_src):
            old_df = old_df.iloc[:-1]
            pq_max_date = old_df['date'].max() if len(old_df) else None
    # 复权锚点漂移检测：当前 qfq 与锚点历史在重叠日期按常数比例缩放 ⇒ 全量重算。
    # 阈值 1e-5（相对）：远超 float32 噪声底线（~1e-7）、远小于任何真实分红因子
    # （≥1e-3）；旧阈值 atol=1e-9 比浮点噪声还紧 ⇒ 纯噪声被误判漂移（2026-12-05
    # sh.600710 实测 ratio=1±2.6e-8 仍触发全量重算）。
    if old_df is not None and len(old_df):
        chk = daily_raw.merge(
            old_df[["date", "close"]].rename(columns={"close": "close_old"}),
            on="date", how="inner")
        if len(chk):
            _c_new = chk["close"].to_numpy(np.float64).astype(np.float32)
            _c_old = chk["close_old"].to_numpy(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                _r = _c_new / _c_old
            _drift = bool(np.nanmax(np.abs(_r - 1.0)) > 1e-5) if _r.size else False
            if _drift:
                print(f"[feature] {code} 复权锚点漂移 → 全量重算")
                old_df, pq_max_date = None, None
                force = True

    daily = build_daily_kline_feature(code, daily_raw, latest_date=pq_max_date)

    m15 = frames[1] if frames is not None else read_kline('m15', code)
    if not m15.empty:
        m15 = _fill_suspended_m15(m15, daily_raw)      # 停牌日补平盘 bar（老口径）
        m15 = build_m15_kline_feature(code, m15, latest_date=pq_max_date)
        m15_value_cols = [c for c in m15.columns if c not in ('date', 'time', 'code')]
        pivoted = m15.pivot_table(index='date', columns='time', values=m15_value_cols, aggfunc='last')
        pivoted.columns = [f'm15_{int(t):04d}_{f}' for f, t in pivoted.columns]
        daily = daily.merge(pivoted.reset_index(), on='date', how='left')

    # 无新数据直接返回老数据
    if daily.empty:
        return old_df, force
    # 增量追加：去掉全 NA 列避免 FutureWarning
    if old_df is not None:
        return pd.concat([old_df, daily.dropna(axis=1, how='all')], ignore_index=True), force
    return daily, force
