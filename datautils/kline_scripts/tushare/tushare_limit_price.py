# -*- coding: utf-8 -*-
"""tushare_limit_price —— 全市场每日涨跌停价本地表（stk_limit 官方口径）

官方口径（tushare doc_id=183）：数据始于 2007-01-04，每交易日 9 点左右更新当日涨跌停价
⇒ 决策日 14:30 盘中即可查当日行。本表按模型窗口自 FLOOR 起逐交易日抓取。

口径定案（2026-11-28 涨跌停幅审计，agent_scratch/c1430_20261128/）：
  1. ratio（涨停幅）优先按名义档 {5%,10%,20%,30%,44%} 与 up/down 双侧 0.01 半进舍入匹配
     （消低价股舍入噪声）；无匹配（退市整理/首日 ±44%/-36% 非对称等特例）回退 up/pre-1。
  2. no_limit = 无涨跌幅日：stk_limit 哨兵值（up=99999.999/dn=0.01，如注册制板上市前 5 个交易日、
     退市整理期首日）或注册制板上市前 5 日规则（创业板 2020-08-24 起 / 科创板 2019-07-22 起 /
     主板 2023-02-17 起 / 北交所 2021-11-15 起）——判板须显式跳过；ratio 取板块名义档作归一化单位。
  3. 历史涨跌停真值仍以问财 updown 表为准（收盘口径）；本表供 price_limit 列与 14:30 判板。

产物: daily_kline_ts/_aux/limit_price.parquet (code,date,ratio,up_limit,down_limit,pre_close,no_limit)
      daily_kline_ts/_aux/limit_price_log.json（已抓交易日，增量锚）
用法:
  python tushare_limit_price.py                       # 增量补库尾（幂等）
  python tushare_limit_price.py --start 2020-01-02    # 冷建全史（≈1640 交易日 ×2 调用 ≈ 25 分钟）
  python tushare_limit_price.py --probe               # 只测最新交易日可查性，不写数据
token: 环境变量 TUSHARE_TOKEN 优先，其次 AshareData/.keys/.tushare_token
"""
import argparse
import bisect
import json
import os
import time

import numpy as np
import pandas as pd
import tushare as ts

from AshareData.paths import ASHARE_ROOT, DAILY_KLINE_TS_DIR
from AshareData.utils.exchanges_utils.a_open import get_trade_date_list

AUX = os.path.join(DAILY_KLINE_TS_DIR, '_aux')
OUT = os.path.join(AUX, 'limit_price.parquet')
LOG = os.path.join(AUX, 'limit_price_log.json')
META = os.path.join(AUX, 'meta_tickers.parquet')
FLOOR = '2020-01-02'
NOMINAL = (0.05, 0.10, 0.20, 0.30, 0.44)
REFORM = {'30': '20200824', '68': '20190722', '43': '20211115',
          '83': '20211115', '87': '20211115', '88': '20211115'}
REFORM_DEFAULT = '20230217'  # 沪深主板注册制（001/002/003/60x）
COLS = ['code', 'date', 'ratio', 'up_limit', 'down_limit', 'pre_close', 'no_limit']
TDS = sorted(get_trade_date_list())
TDS_POS = {d: i for i, d in enumerate(TDS)}


def _pro():
    tok = os.environ.get('TUSHARE_TOKEN')
    if not tok:
        tok = open(os.path.join(ASHARE_ROOT, '.keys', '.tushare_token')).read().strip()
    return ts.pro_api(tok)


def _r2(x):
    return np.floor(x * 100.0 + 0.5) / 100.0  # 0.01 半进舍入（交易所口径，float 银行家舍入会错）


def _snap_ratio(pre, up, dn):
    for r in NOMINAL:
        if _r2(pre * (1 + r)) == up and _r2(pre * (1 - r)) == dn:
            return r
    return up / pre - 1 if pre > 0 else np.nan


def _no_limit(ts_code, ld, td):
    bare = ts_code.split('.')[0]
    reform = REFORM.get(bare[:2], REFORM_DEFAULT)
    return ld >= reform and (TDS_POS[td] - bisect.bisect_left(TDS, ld)) < 5


def _board_nominal(ts_code):
    bare = ts_code.split('.')[0][:2]
    return 0.30 if bare in ('43', '83', '87', '88') else (0.20 if bare in ('30', '68') else 0.10)


def _fetch_limit_rows(pro, td):
    """分页取限价及接口自带前收盘价；不以日行情 inner join 丢掉停牌股。"""
    parts = []
    seen = set()
    for offset in range(0, 100000, 5000):
        page = pro.stk_limit(trade_date=td, limit=5000, offset=offset,
                             fields='ts_code,trade_date,pre_close,up_limit,down_limit')
        if page is None:
            raise ValueError('stk_limit returned no response')
        if page.empty:
            break
        required = ['ts_code', 'trade_date', 'pre_close', 'up_limit', 'down_limit']
        if page[required].isna().any().any():
            raise ValueError('stk_limit contains missing required values')
        if not page['trade_date'].astype(str).eq(td).all():
            raise ValueError('stk_limit returned a different date')
        codes = set(page['ts_code'])
        if len(codes) != len(page) or seen.intersection(codes):
            raise ValueError('stk_limit pagination contains duplicate stocks')
        seen.update(codes)
        parts.append(page)
        if len(page) < 5000:
            break
    else:
        raise ValueError('stk_limit pagination did not terminate')
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def fetch_date(pro, td, universe, list_date):
    for a in range(3):
        try:
            sl = _fetch_limit_rows(pro, td)
            break
        except Exception as e:
            print(f'  retry {td}: {type(e).__name__}')
            time.sleep(1.5)
    else:
        return None
    if sl.empty:
        return pd.DataFrame(columns=COLS)
    m = sl[sl['ts_code'].isin(universe)]
    if not len(m):
        return pd.DataFrame(columns=COLS)
    codes = m['ts_code'].str.replace(r'^(\d+)\.(\w+)$', r'\2.\1', regex=True).str.lower()
    pre = m['pre_close'].to_numpy(float)
    up = m['up_limit'].to_numpy(float)
    dn = m['down_limit'].to_numpy(float)
    nl = [u >= 99999 or d <= 0.01 or _no_limit(c, list_date.get(c, td), td)
          for c, u, d in zip(m['ts_code'], up, dn)]
    ratio = [(_board_nominal(c) if n else _snap_ratio(p, u, d))
             for c, p, u, d, n in zip(m['ts_code'], pre, up, dn, nl)]
    return pd.DataFrame({'code': codes.to_numpy(), 'date': int(td), 'ratio': ratio,
                         'up_limit': up, 'down_limit': dn, 'pre_close': pre, 'no_limit': nl},
                        columns=COLS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', default=None, help='从该日起重抓（含已抓日期，合并覆盖）')
    ap.add_argument('--end', default=None, help='截止日（默认今天）')
    ap.add_argument('--probe', action='store_true', help='只测最新交易日可查性，不写数据')
    args = ap.parse_args()
    pro = _pro()

    meta = pd.read_parquet(META)
    universe = set(meta['ts_code'])
    list_date = dict(zip(meta['ts_code'], meta['list_date'].astype(str)))
    end = (args.end or time.strftime('%Y%m%d')).replace('-', '')

    if args.probe:
        td = next((d for d in reversed(TDS) if d <= end), None)
        df = fetch_date(pro, td, universe, list_date)
        if df is None or df.empty:
            raise SystemExit(f'[ALERT] probe {td}: 限价数据不可用')
        print(f'probe {td}: {len(df)} 行')
        print(df.head(3).to_string())
        return

    log = set()
    if os.path.exists(LOG):
        with open(LOG) as handle:
            log = set(json.load(handle))
    if args.start:
        todo = [d for d in TDS if max(FLOOR.replace('-', ''), args.start.replace('-', '')) <= d <= end]
    else:
        todo = [d for d in TDS if FLOOR.replace('-', '') <= d <= end and d not in log]
    print(f'目标 {len(todo)} 个交易日（{todo[0] if todo else "-"} .. {todo[-1] if todo else "-"}）')

    parts, failed = [], []
    for i, td in enumerate(todo):
        df = fetch_date(pro, td, universe, list_date)
        if df is not None and len(df):
            parts.append(df)
            log.add(td)
        else:
            failed.append(td)
        if i % 50 == 0:
            print(f'[{i}/{len(todo)}] {td} {0 if df is None else len(df)} 行')
        time.sleep(0.16)
    if not parts:
        if failed:
            raise SystemExit(f'[ALERT] 限价缺失 {len(failed)} 个交易日: {failed}')
        print('无新数据')
        return

    new = pd.concat(parts, ignore_index=True)
    old = pd.read_parquet(OUT) if os.path.exists(OUT) else None
    all_df = new if old is None else pd.concat([old, new], ignore_index=True)
    all_df = (all_df.drop_duplicates(['code', 'date'], keep='last')
              .sort_values(['code', 'date']).reset_index(drop=True))
    all_df.to_parquet(OUT, index=False)
    with open(LOG, 'w') as handle:
        json.dump(sorted(log), handle)
    print(f'落盘 {OUT}: {len(all_df)} 行, {all_df["code"].nunique()} 票, '
          f'{all_df["date"].nunique()} 个交易日, no_limit={int(all_df["no_limit"].sum())}')
    if failed:
        raise SystemExit(f'[ALERT] 限价缺失 {len(failed)} 个交易日（成功日期已保存，下次重试缺口）: {failed}')


if __name__ == '__main__':
    main()
