# -*- coding: utf-8 -*-
"""build_c1430 —— 新目录 loader_npy_c1430 全量构建（完整日行 + 1430 决策行，全部新算）。

新目录自包含、不依赖老目录（dataloader 换根即切）：
  <out>/kline/         完整日行分页 npy —— build_merged_feature(rebuild=True) 从 raw 新算
                       （顺带消除老表封存页陈旧问题；口径含 price_limit 切 stk_limit 表）
  <out>/kline_1430/    1430 决策行分页 npy —— c1430_features.build_c1430_frame（同列同日期）
  <out>/updown_c1430/  伪涨停键表（m15 判板 + 问财历史推连板；seal 两列 0）
  <out>/market_c1430/  14:30 截面聚合键表（伪 pctChg/量额/涨跌停家数）
  <out>/updown|market|ann|pct_rank|longhu|event|traits/   老目录拷贝（不涉及改动）

滚动窗装配（dataloader 切换后）：kline[T-59..T-1] + kline_1430[T]；
updown/market 同理（历史位真值表 + 尾位 c1430 表）。

用法:
  python build_c1430_feature.py [--codes 8] [--workers 8] [--skip-copy]
  --codes N   只跑前 N 只（冒烟；产物同全量契约，可续跑覆盖）
"""
import argparse
import functools
import glob
import json
import multiprocessing as mp
import os
import shutil
import time

import numpy as np
import pandas as pd

from AshareData.paths import BUILT_DATA_DIR, DAILY_KLINE_TS_DIR
from AshareData.datautils.dataloaders.feature_build.feature_calc import (
    build_merged_feature, read_kline)
from AshareData.datautils.dataloaders.feature_build.c1430_features import build_c1430_frame
from AshareData.datautils.dataloaders.feature_build.model_ready import (
    PAGE_SIZE, UPDOWN_SUB_COLUMNS, MARKET_SUB_COLUMNS)

OLD_ROOT = os.path.join(BUILT_DATA_DIR, 'loader_npy')
NEW_ROOT = os.path.join(BUILT_DATA_DIR, 'loader_npy_c1430')
LIMIT_PQ = os.path.join(DAILY_KLINE_TS_DIR, '_aux', 'limit_price.parquet')
UPDOWN_PQ = os.path.join(BUILT_DATA_DIR, 'misc', 'updown_limit.parquet')
COPY_DIRS = ['updown', 'market', 'ann', 'pct_rank', 'longhu', 'event', 'traits']

LIM_GROUPS = {}   # code -> (dates str[], up[], dn[], nolim[])
UP_GROUPS = {}    # bare_code -> df(trade_date_idx, is_limit_up, consecutive_days)


# ---------------- 落盘 ----------------
def write_pages(root, code, df, canon):
    """同 build_all_feature._write_pages 契约：按 trade_date_idx 升序、PAGE_SIZE 分页、float32。"""
    cols = sorted(canon)
    extra = (set(df.columns) - {'date', 'code'}) - set(cols)
    if extra:
        print(f'[c1430][{code}] WARN 额外列丢弃: {sorted(extra)[:6]}', flush=True)
    d = df.sort_values('trade_date_idx', kind='stable')
    x = d.reindex(columns=cols).to_numpy(dtype=np.float32)
    outd = os.path.join(root, code)
    os.makedirs(outd, exist_ok=True)
    for p in glob.glob(os.path.join(outd, 'part_*.npy')):
        os.remove(p)
    pid = os.getpid()
    k = 0
    for i in range(0, len(x), PAGE_SIZE):
        tmp = os.path.join(outd, f'part_{k:05d}.tmp{pid}.npy')
        np.save(tmp, x[i:i + PAGE_SIZE])
        os.replace(tmp, os.path.join(outd, f'part_{k:05d}.npy'))
        k += 1


def save_cols(root, cols):
    os.makedirs(root, exist_ok=True)
    tmp = os.path.join(root, f'columns.json.tmp{os.getpid()}')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump({'cols': sorted(cols)}, f)
    os.replace(tmp, os.path.join(root, 'columns.json'))


def save_key_table_at(root, name, df, cols, source='build_c1430_feature'):
    """loader_tables.save_key_table 同契约（keys=tdi*100000+code_idx 升序 + vals + meta）。"""
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    use = [c for c in cols if c not in ('trade_date_idx', 'code_idx')]
    for c in cols:
        if c not in df.columns:
            df[c] = np.float32(0.0)
    keys = df['trade_date_idx'].to_numpy(dtype=np.int64) * 100000 \
        + (df['code_idx'].to_numpy(dtype=np.int64) if 'code_idx' in cols else 0)
    vals = df[use].to_numpy(dtype=np.float32)
    order = np.argsort(keys, kind='stable')
    keys, vals = keys[order], vals[order]
    pid = os.getpid()
    for fname, arr in (('keys.npy', keys), ('vals.npy', vals)):
        tmp = os.path.join(d, f'{fname}.tmp{pid}.npy')
        np.save(tmp, arr)
        os.replace(tmp, os.path.join(d, fname))
    meta = {'cols': use, 'default': 0.0, 'rows': int(len(keys)), 'source': source}
    tmp = os.path.join(d, f'meta.json.tmp{pid}')
    with open(tmp, 'w', encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False)
    os.replace(tmp, os.path.join(d, 'meta.json'))
    return int(len(keys))


# ---------------- 单票处理（fork worker） ----------------
def _process(code, canon):
    t0 = time.time()
    raw_df = pd.read_csv(f'{DAILY_KLINE_TS_DIR}/{code}.csv', dtype={'date': str})
    if len(raw_df) < 60:
        # 短史票（新股等）：< 60 行填不满特征窗，窗口质量门本就整窗剔除，跳过
        return {'code': code, 'n': 0, 'ud': [], 'stat': np.zeros((0, 4)),
                'ok': True, 'msg': 'short'}
    df_full, _ = build_merged_feature(code, rebuild=True)     # 完整日行：raw 新算
    if df_full is None or not len(df_full):
        return {'code': code, 'n': 0, 'ud': [], 'stat': np.zeros((0, 4)), 'ok': False,
                'msg': 'no data'}
    qfq_df = read_kline('daily', code)
    m15_df = read_kline('m15', code)
    bare = code.split('.')[1]

    lg = LIM_GROUPS.get(code)
    lim_map = ({str(int(dd)): (float(u), float(dn), bool(nl))
                for dd, u, dn, nl in zip(*lg)} if lg is not None else {})
    updown_df = UP_GROUPS.get(bare)

    df_1430, ud_df, valid, st_arr = build_c1430_frame(
        df_full, raw_df, qfq_df, m15_df, lim_map, updown_df)

    write_pages(os.path.join(NEW_ROOT, 'kline'), code, df_full, canon)
    write_pages(os.path.join(NEW_ROOT, 'kline_1430'), code, df_1430, canon)
    ud = ud_df.to_dict('records') if len(ud_df) else []
    stat = np.column_stack([
        df_1430['trade_date_idx'].to_numpy(float)[valid],
        df_1430['pctChg'].to_numpy(float)[valid],
        df_1430['amount'].to_numpy(float)[valid],
        st_arr[valid],
    ])
    return {'code': code, 'n': int(len(df_full)), 'ud': ud, 'stat': stat,
            'ok': True, 'msg': f'{time.time() - t0:.1f}s'}


def _compute_canon(code):
    """首票单独跑（定全局列序）；返回 (df_full, df_1430, ud, stat, canon)。"""
    df_full, _ = build_merged_feature(code, rebuild=True)
    if df_full is None or not len(df_full):
        raise RuntimeError(f'{code} 无数据，无法定列序')
    canon = tuple(sorted(set(df_full.columns) - {'date', 'code'}))
    return code, canon


# ---------------- 主流程 ----------------
def main():
    global NEW_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument('--codes', type=int, default=0, help='只跑前 N 只（0=全量）')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--skip-copy', action='store_true')
    ap.add_argument('--out', default=NEW_ROOT)
    args = ap.parse_args()
    NEW_ROOT = args.out

    codes = sorted(f[:-4] for f in os.listdir(DAILY_KLINE_TS_DIR)
                   if f.endswith('.csv') and not f.startswith('_'))
    if args.codes:
        codes = codes[:args.codes]
    print(f'[c1430] {len(codes)} 票 → {NEW_ROOT}', flush=True)

    if not args.skip_copy:
        for name in COPY_DIRS:
            src = os.path.join(OLD_ROOT, name)
            if os.path.isdir(src):
                dst = os.path.join(NEW_ROOT, name)
                if not os.path.isdir(dst):
                    shutil.copytree(src, dst)
                    print(f'[c1430] 拷贝 {name}', flush=True)

    # 键表源（fork 继承共享）
    global LIM_GROUPS, UP_GROUPS
    lim = pd.read_parquet(LIMIT_PQ)
    for code, g in lim.groupby('code', sort=False):
        LIM_GROUPS[code] = (g['date'].to_numpy(), g['up_limit'].to_numpy(),
                            g['down_limit'].to_numpy(), g['no_limit'].to_numpy())
    del lim
    up = pd.read_parquet(UPDOWN_PQ)
    for bare, g in up.groupby('code', sort=False):
        UP_GROUPS[str(bare)] = g[['trade_date_idx', 'is_limit_up', 'consecutive_days']]
    del up
    print(f'[c1430] limit {len(LIM_GROUPS)} 票 / updown {len(UP_GROUPS)} 票', flush=True)

    # 首票定列序
    code0, canon = _compute_canon(codes[0])
    print(f'[c1430] 列序 {len(canon)} 列（源 {code0}）', flush=True)
    save_cols(os.path.join(NEW_ROOT, 'kline'), canon)
    save_cols(os.path.join(NEW_ROOT, 'kline_1430'), canon)

    first = _process(code0, canon)
    results = [first]
    t0 = time.time()
    with mp.get_context('fork').Pool(args.workers) as pool:
        fn = functools.partial(_process, canon=canon)
        for i, r in enumerate(pool.imap_unordered(fn, codes[1:], chunksize=4), 2):
            results.append(r)
            if i % 200 == 0:
                el = time.time() - t0
                print(f'[c1430] {i}/{len(codes)} {el:.0f}s '
                      f'({el / (i - 1):.2f}s/票)', flush=True)

    # 汇总 updown_c1430 / market_c1430
    ud_all = [r for x in results for r in x['ud']]
    stat_all = np.concatenate([x['stat'] for x in results if len(x['stat'])]) \
        if any(len(x['stat']) for x in results) else np.zeros((0, 4))
    fails = [x['code'] for x in results if not x['ok']]
    print(f'[c1430] 完成 {len(results)} 票, 失败 {len(fails)}'
          + (f' {fails[:10]}' if fails else ''), flush=True)

    if ud_all:
        n = save_key_table_at(NEW_ROOT, 'updown_c1430',
                              pd.DataFrame(ud_all), UPDOWN_SUB_COLUMNS)
        print(f'[c1430] updown_c1430 {n} 行', flush=True)
    if len(stat_all):
        s = pd.DataFrame(stat_all, columns=['trade_date_idx', 'pctChg', 'amount', 'st'])
        g = s.groupby('trade_date_idx')
        market = pd.DataFrame({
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
        market = market[MARKET_SUB_COLUMNS]
        n = save_key_table_at(NEW_ROOT, 'market_c1430', market, MARKET_SUB_COLUMNS)
        print(f'[c1430] market_c1430 {n} 天', flush=True)

    total = sum(x['n'] for x in results)
    print(f'[c1430] DONE total_rows={total} elapsed={time.time() - t0:.0f}s', flush=True)
    if fails:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
