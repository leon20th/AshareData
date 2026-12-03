# -*- coding: utf-8 -*-
"""update_c1430 —— 1430 行增量更新引擎（盘中今日行 / 日更钩子共用金函数）。

背景（2026-12-03）：kline_1430 页此前只由 build_c1430_feature 全量冷建（~15min），
每日链（build_all_feature）只写 kline 页 ⇒ 日更后两表行数错位、use_c1430 装载即崩。
本模块补增量引擎，两入口共用 build_c1430_frame 金函数（训练回放/实盘同源）：

  1. c1430_today_code(code, today8) —— 盘中 14:30~15:00（或收盘后补跑）：
     今天伪日K（m15 前 12 根聚合，pseudo_bar 口径）合成**内存临时行**注入
     read_kline('daily')/raw 帧（不碰日K源 CSV；收盘后真实行经 feature_calc 的
     尾行修正机制覆盖），今天行写 kline/kline_1430 尾页 + 今天键行。
     kline 今天行 = 临时行（1430 模式下其差异列被覆盖层取代、收盘后自动修正）；
     kline_1430 今天行 = 终值（14:30 口径只依赖 ≤14:30 数据与 T-1 状态）。
  2. c1430_sync_code(code, df_full) —— 日更钩子（build_all_feature.process_feature
     调用）：df_full 已在手 ⇒ 顺手产 1430 新行写 kline_1430 尾页 + 键行；
     无新行秒退（kline_1430 历史行由冷建冻结）。成本 ≈ 新行票每票几十 ms。

键表契约同 build_c1430_feature.save_key_table_at（keys=tdi*100000+code_idx 升序
+ vals float32 + meta.json）。增量写（幂等、全覆盖）：
  - updown_c1430：按 key 精确 upsert（未出现的 key 原样保留）；
  - market_c1430：**从 kline_1430 尾页按日重聚**（store 即真相，不受各票新旧不齐
    的覆盖性陷阱影响），按 tdi upsert。
limit_price.parquet 缺当日行（盘中 stk_limit 未发布）⇒ 按 stock_utils.
get_price_limit 的 ratio 规则合成 up/down（preclose×(1±ratio) 取整到分；
no_limit=哨兵 99999.999/0.01 同官方表口径），当晚官方行落地后重建自动校正。
"""
from __future__ import annotations

import glob
import json
import os
import time

import numpy as np
import pandas as pd

from AshareData.paths import BUILT_DATA_DIR, DAILY_KLINE_TS_DIR
from AshareData.utils.exchanges_utils.stock_utils import get_price_limit
from AshareData.datautils.dataloaders.feature_build import feature_calc
from AshareData.datautils.dataloaders.feature_build.feature_calc import (
    build_merged_feature, read_kline)
from AshareData.datautils.dataloaders.feature_build.c1430_features import (
    build_c1430_frame, pseudo_bar)
from AshareData.datautils.dataloaders.feature_build.model_ready import (
    PAGE_SIZE, UPDOWN_SUB_COLUMNS, MARKET_SUB_COLUMNS)

ROOT = os.path.join(BUILT_DATA_DIR, 'loader_npy_c1430')
KLINE_DIR = os.path.join(ROOT, 'kline')
KLINE1430_DIR = os.path.join(ROOT, 'kline_1430')
LIMIT_PQ = os.path.join(DAILY_KLINE_TS_DIR, '_aux', 'limit_price.parquet')
UPDOWN_PQ = os.path.join(BUILT_DATA_DIR, 'misc', 'updown_limit.parquet')

_LIM = None
_UP = None


# ---------------- 源表（进程级缓存） ----------------
def _lim_up():
    global _LIM, _UP
    if _LIM is None:
        lim = pd.read_parquet(LIMIT_PQ)
        _LIM = {c: (g['date'].to_numpy(), g['up_limit'].to_numpy(),
                    g['down_limit'].to_numpy(), g['no_limit'].to_numpy())
                for c, g in lim.groupby('code', sort=False)}
        up = pd.read_parquet(UPDOWN_PQ)
        _UP = {str(b): g[['trade_date_idx', 'is_limit_up', 'consecutive_days']]
               for b, g in up.groupby('code', sort=False)}
    return _LIM, _UP


def lim_map_for(code, raw_df):
    """{date8: (up, dn, no_limit)}：limit_price.parquet 为准；缺日按 ratio 规则合成。"""
    lims, _ = _lim_up()
    out = {}
    lg = lims.get(code)
    if lg is not None:
        for dd, u, dn, nl in zip(*lg):
            out[str(int(dd))] = (float(u), float(dn), bool(nl))
    dates = [str(x).replace('-', '') for x in raw_df['date']]
    pre = raw_df['preclose'].astype(float).tolist()
    st = (raw_df['isST'] if 'isST' in raw_df.columns
          else pd.Series([0.0] * len(raw_df))).astype(float).tolist()
    for i, d in enumerate(dates):
        if d in out or not (pre[i] > 0):
            continue
        ratio = float(get_price_limit(code, bool(st[i]), False, d) or 0.0)
        if ratio <= 0:
            out[d] = (99999.999, 0.01, True)
        else:
            out[d] = (round(pre[i] * (1 + ratio), 2),
                      round(pre[i] * (1 - ratio), 2), False)
    return out


# ---------------- 页落盘（封存页不动、尾页恒写；同 build_all_feature._write_pages 契约） ----------------
def _stored_cols(kline_dir):
    with open(os.path.join(kline_dir, 'columns.json'), encoding='utf-8') as f:
        return json.load(f)['cols']


def write_code_pages(kline_dir, code, df):
    """df（含 trade_date_idx 列）→ kline_dir/code 分页 npy；列序锁 columns.json。"""
    cols = _stored_cols(kline_dir)
    missing = [c for c in cols if c not in df.columns]
    assert not missing, f'{code} 缺列 {missing}'
    d = os.path.join(kline_dir, code)
    os.makedirs(d, exist_ok=True)
    x = df.sort_values('trade_date_idx', kind='stable').reindex(columns=cols)
    x = x.to_numpy(dtype=np.float32)
    n = x.shape[0]
    n_pages = (n + PAGE_SIZE - 1) // PAGE_SIZE if n else 0
    for k in range(max(0, n_pages - 1)):
        target = os.path.join(d, f'part_{k:05d}.npy')
        if not os.path.exists(target):
            tmp = f'{target}.tmp{os.getpid()}.npy'
            np.save(tmp, x[k * PAGE_SIZE:(k + 1) * PAGE_SIZE])
            os.replace(tmp, target)
    if n_pages:
        target = os.path.join(d, f'part_{n_pages - 1:05d}.npy')
        tmp = f'{target}.tmp{os.getpid()}.npy'
        np.save(tmp, x[(n_pages - 1) * PAGE_SIZE:])
        os.replace(tmp, target)
    for p in glob.glob(os.path.join(d, 'part_*.npy')):
        try:
            k = int(os.path.splitext(os.path.basename(p))[0].split('_')[1])
        except (ValueError, IndexError):
            continue
        if k >= n_pages:
            os.remove(p)
    return int(n)


def _stored_tail_tdi(kline_dir, code):
    parts = sorted(glob.glob(os.path.join(kline_dir, code, 'part_*.npy')))
    if not parts:
        return -1
    cols = _stored_cols(kline_dir)
    a = np.load(parts[-1], mmap_mode='r')
    return int(a[-1, cols.index('trade_date_idx')])


# ---------------- 键表（updown 按 key upsert；market 从 store 重聚，全覆盖幂等） ----------------
def write_key_rows(name, df_new, cols):
    """loader_tables.save_key_table 同契约；按 key 精确 upsert（未出现 key 保留）。"""
    d = os.path.join(ROOT, name)
    os.makedirs(d, exist_ok=True)
    use = [c for c in cols if c not in ('trade_date_idx', 'code_idx')]
    for c in cols:
        if c not in df_new.columns:
            df_new[c] = np.float32(0.0)
    new_keys = (df_new['trade_date_idx'].to_numpy(np.int64) * 100000
                + (df_new['code_idx'].to_numpy(np.int64) if 'code_idx' in cols else 0))
    new_vals = df_new[use].to_numpy(np.float32)
    kp, vp = os.path.join(d, 'keys.npy'), os.path.join(d, 'vals.npy')
    if os.path.exists(kp):
        ok = np.load(kp)
        ov = np.load(vp)
        keep = ~np.isin(ok, new_keys)
        ok, ov = ok[keep], ov[keep]
    else:
        ok = np.zeros(0, np.int64)
        ov = np.zeros((0, len(use)), np.float32)
    keys = np.concatenate([ok, new_keys])
    vals = np.concatenate([ov, new_vals])
    order = np.argsort(keys, kind='stable')
    keys, vals = keys[order], vals[order]
    pid = os.getpid()
    for fname, arr in (('keys.npy', keys), ('vals.npy', vals)):
        tmp = os.path.join(d, f'{fname}.tmp{pid}.npy')
        np.save(tmp, arr)
        os.replace(tmp, os.path.join(d, fname))
    meta = {'cols': use, 'default': 0.0, 'rows': int(len(keys)),
            'source': 'update_c1430'}
    tmp = os.path.join(d, f'meta.json.tmp{pid}')
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False)
    os.replace(tmp, os.path.join(d, 'meta.json'))
    return int(len(keys))


def _market_from_store(tdi_min):
    """market_c1430 行（tdi >= tdi_min）从 kline_1430 尾页 + updown_c1430 键重聚。

    store 即真相：各票页行数不齐/新旧混杂都得到全截面覆盖；按 tdi upsert 幂等。
    """
    d = os.path.join(ROOT, 'updown_c1430')
    st_map = {}
    if os.path.exists(os.path.join(d, 'keys.npy')):
        uk = np.load(os.path.join(d, 'keys.npy'))
        uv = np.load(os.path.join(d, 'vals.npy'))   # use[0] = is_limit_up
        sel = (uk // 100000) >= tdi_min
        st_map = {int(k): int(v) for k, v in zip(uk[sel], uv[sel][:, 0])}
    cols = _stored_cols(KLINE1430_DIR)
    pi = cols.index('trade_date_idx')
    pc = cols.index('code_idx')
    pp = cols.index('pctChg')
    pa = cols.index('amount')
    rows = []
    for name in sorted(os.listdir(KLINE1430_DIR)):
        pdir = os.path.join(KLINE1430_DIR, name)
        if not os.path.isdir(pdir):
            continue
        parts = sorted(glob.glob(os.path.join(pdir, 'part_*.npy')))
        if not parts:
            continue
        a = np.load(parts[-1], mmap_mode='r')
        t = a[:, pi].astype(np.int64)
        m = t >= tdi_min
        if not m.any():
            continue
        t = t[m]
        cidx = a[m, pc].astype(np.int64)
        st = np.array([st_map.get(int(tt) * 100000 + int(cc), 0)
                       for tt, cc in zip(t, cidx)], dtype=np.float64)
        rows.append(np.column_stack([t.astype(np.float64),
                                     a[m, pp].astype(np.float64),
                                     a[m, pa].astype(np.float64), st]))
    if not rows:
        return {}
    s = pd.DataFrame(np.concatenate(rows, axis=0),
                     columns=['trade_date_idx', 'pctChg', 'amount', 'st'])
    g = s.groupby('trade_date_idx')
    mkt = pd.DataFrame({
        'trade_date_idx': g.size().index.to_numpy(np.int64),
        'avg_pctChg': g['pctChg'].mean().to_numpy(),
        'amount_sum': g['amount'].sum().to_numpy(),
        'zhangting_count': g['st'].apply(lambda x: int((x == 1).sum())).to_numpy(),
        'dieting_count': g['st'].apply(lambda x: int((x == -1).sum())).to_numpy(),
        'up_count': g['pctChg'].apply(lambda x: int((x > 0).sum())).to_numpy(),
        'down_count': g['pctChg'].apply(lambda x: int((x < 0).sum())).to_numpy(),
        'flat_count': g['pctChg'].apply(lambda x: int((x == 0).sum())).to_numpy(),
        'stock_count': g.size().to_numpy(),
    })
    return {'market_c1430': write_key_rows('market_c1430', mkt[MARKET_SUB_COLUMNS],
                                           MARKET_SUB_COLUMNS)}


def finish_key_tables(ud_rows, tdi_min):
    """键表收尾：updown_c1430 upsert + market_c1430 重聚（tdi >= tdi_min）。"""
    out = {}
    if ud_rows:
        out['updown_c1430'] = write_key_rows(
            'updown_c1430', pd.DataFrame(ud_rows), UPDOWN_SUB_COLUMNS)
    out.update(_market_from_store(int(tdi_min)))
    return out


# ---------------- 金函数同源的单票 1430 行 ----------------
def _c1430_frame(code, df_full, raw_df, qfq_df, m15_df):
    """build_c1430_frame 同源装配（lim 缺日合成）→ (df_1430, ud_df, valid, st_arr)。"""
    lim_map = lim_map_for(code, raw_df)
    bare = code.split('.')[1]
    return build_c1430_frame(df_full, raw_df, qfq_df, m15_df,
                             lim_map, _lim_up()[1].get(bare))


def c1430_sync_code(code, df_full):
    """日更钩子：df_full（build_merged_feature 产物）→ kline_1430 尾页 + 新日键行。

    t0 = 该票 kline_1430 已存尾行 tdi（先读后写）；df 落后于 store（max<t0）秒退，
    同日行照算（盘中临时行的官方 lim 精修走这条）。返回 (ud_rows, t0)。
    """
    t0 = _stored_tail_tdi(KLINE1430_DIR, code)
    new_tdi = int(df_full['trade_date_idx'].max())
    if new_tdi < t0:
        return [], t0
    raw_df = pd.read_csv(f'{DAILY_KLINE_TS_DIR}/{code}.csv', dtype={'date': str})
    qfq_df = read_kline('daily', code)
    m15_df = read_kline('m15', code)
    df_1430, ud_df, valid, st_arr = _c1430_frame(code, df_full, raw_df, qfq_df, m15_df)
    write_code_pages(KLINE1430_DIR, code, df_1430)
    ud = [r for r in (ud_df.to_dict('records') if len(ud_df) else [])
          if int(r['trade_date_idx']) >= t0]
    return ud, t0


def c1430_today_code(code, today8):
    """盘中入口：今天临时行（伪日K）→ 双尾页 + 今天键行。返回 (ud_rows, t0)。

    m15 今天不足 12 根（≤1430）⇒ 返回 ([], -1)（今日无法产 1430 行，跳过该票）。
    """
    raw_hist = pd.read_csv(f'{DAILY_KLINE_TS_DIR}/{code}.csv', dtype={'date': str})
    if len(raw_hist) < 60:
        return [], -1
    m15_df = read_kline('m15', code)
    day = m15_df[m15_df['date'].astype(str).str.replace('-', '') == today8]
    bar = pseudo_bar(day.sort_values('time') if len(day) else day)
    if bar is None:
        return [], -1
    o, h, l, c, v, a = bar
    pre_raw = float(raw_hist['close'].iloc[-1])           # 今天 preclose = 昨收（raw）
    if not pre_raw > 0:
        return [], -1
    qfq_hist = read_kline('daily', code)
    if not len(qfq_hist):
        return [], -1
    scale = float(qfq_hist['close'].iloc[-1]) / pre_raw   # = qfq_preclose(T)/pre_raw(T)
    pct = (c / pre_raw - 1.0) * 100.0
    d_iso = f'{today8[:4]}-{today8[4:6]}-{today8[6:]}'
    is_st = float(raw_hist['isST'].iloc[-1] or 0) if 'isST' in raw_hist.columns else 0.0

    def _row(frame, iso):
        r = {col: np.nan for col in frame.columns}
        r.update({'date': d_iso if iso else today8, 'code': code,
                  'volume': v, 'amount': a, 'turn': np.nan,
                  'tradestatus': 1.0, 'pctChg': pct})
        if iso:      # raw 空间
            r.update({'open': o, 'high': h, 'low': l, 'close': c,
                      'preclose': pre_raw})
        else:        # qfq 空间（scale = 昨收对齐，两式恒等）
            r.update({'open': o * scale, 'high': h * scale, 'low': l * scale,
                      'close': c * scale,
                      'preclose': float(qfq_hist['close'].iloc[-1])})
        if 'isST' in frame.columns:
            r['isST'] = is_st
        return pd.DataFrame([r]).reindex(columns=frame.columns)

    raw_row = _row(raw_hist, iso=True)
    qfq_row = _row(qfq_hist, iso=False)
    raw_ext = pd.concat([raw_hist, raw_row], ignore_index=True)
    qfq_ext = pd.concat([qfq_hist, qfq_row], ignore_index=True)

    code_outer = code
    orig = feature_calc.read_kline

    def _wrapped(kline_type='daily', code=None, end_date=None, **kw):
        df = orig(kline_type, code, end_date, **kw)
        if kline_type == 'daily' and code == code_outer and len(df):
            df = pd.concat([df, qfq_row.reindex(columns=df.columns)],
                           ignore_index=True)
        return df

    t0 = _stored_tail_tdi(KLINE1430_DIR, code)
    feature_calc.read_kline = _wrapped
    try:
        df_full, _ = build_merged_feature(code, rebuild=False)
    finally:
        feature_calc.read_kline = orig
    if df_full is None or not len(df_full):
        return [], -1
    df_1430, ud_df, valid, st_arr = _c1430_frame(
        code, df_full, raw_ext, qfq_ext, m15_df)
    write_code_pages(KLINE_DIR, code, df_full)
    write_code_pages(KLINE1430_DIR, code, df_1430)
    ud = [r for r in (ud_df.to_dict('records') if len(ud_df) else [])
          if int(r['trade_date_idx']) >= t0]
    return ud, t0


# ---------------- 驱动（--today 全市场） ----------------
def update_today(today8, codes=None, workers=8):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    if codes is None:
        codes = sorted(f[:-4] for f in os.listdir(DAILY_KLINE_TS_DIR)
                       if f.endswith('.csv') and not f.startswith('_'))
    print(f'[c1430-today] {len(codes)} 票 → {today8}', flush=True)
    ud_all, t0_min, done, skipped = [], None, 0, 0
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(c1430_today_code, c, today8): c for c in codes}
        for i, fut in enumerate(as_completed(futs), 1):
            ud, t0c = fut.result()
            ud_all.extend(ud)
            if t0c >= 0:
                t0_min = t0c if t0_min is None else min(t0_min, t0c)
                done += 1
            else:
                skipped += 1
            if i % 500 == 0:
                print(f'[c1430-today] {i}/{len(codes)} {time.time() - t0:.0f}s', flush=True)
    if t0_min is None:
        print('[c1430-today] 无票产出（m15 今天不足？）', flush=True)
        return {}
    # 副表补齐（2026-12-03）：updown/market 主键表随盘中链重发布——窗口历史位读
    # 这两张表，晚更缺席时近几日会读到默认值。来源=已有 parquet（增量、秒级）；
    # parquet 本身由每晚全量链的刮取步维护。
    from AshareData.datautils.dataloaders.feature_build.extra_features import (
        publish_updown_npy, build_market_features)
    publish_updown_npy()
    build_market_features(update=True)
    n = finish_key_tables(ud_all, t0_min)
    print(f'[c1430-today] 完成 有行 {done} 票 / 跳过 {skipped} 票（m15 今天不足）'
          f'  键表 {n}  elapsed={time.time() - t0:.0f}s', flush=True)
    return n


def main():
    import argparse
    ap = argparse.ArgumentParser(description='1430 行增量更新（盘中今日行）')
    ap.add_argument('--today', default='', help='目标日 YYYYMMDD（缺省=今天，盘中窗口校验）')
    ap.add_argument('--codes', type=int, default=0, help='只跑前 N 只（0=全量）')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    from AshareData.utils.exchanges_utils.a_open import (
        get_target_trade_date, is_c1430_window)
    today8 = a.today.replace('-', '')
    if not today8:
        if not is_c1430_window():
            raise SystemExit('不在 14:30~15:00 盘中窗口（或今天非交易日）；'
                             '盘后补跑请显式 --today YYYYMMDD')
        today8 = get_target_trade_date(c1430=True)
    codes = None
    if a.codes:
        codes = sorted(f[:-4] for f in os.listdir(DAILY_KLINE_TS_DIR)
                       if f.endswith('.csv') and not f.startswith('_'))[:a.codes]
    update_today(today8, codes=codes, workers=a.workers)


if __name__ == '__main__':
    main()
