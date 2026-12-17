# -*- coding: utf-8 -*-
"""update_m15 —— 共用 15 分钟线更新器（新浪 + baostock；两套日K管线共用）。

数据源与路由（按缺口日期分流，同一票可两边都走）:
  - 新浪窗内（近 ~62 交易日）的缺口 → 新浪（getKLineData，快、并发 6 线程）
  - 更早的缺口 → baostock，只覆盖「真正缺的日期」：相邻缺口归并成小段，单段 ≤ MAX_BS_SEG_TD
    个交易日，单线程、逐段落盘续传（多年度大跨度单请求会卡死/超时，禁止把中间已入库的年份重拉）
  - 产物固定写共用库 m15_kline_ts/（tushare 管线与 mix_source 管线共用同一份 m15）。

依赖日线参照库（--daily-ref；update_all 中排在本步之前的日K步）:
  - 票池来自参照库 meta_tickers.parquet，上市/退市边界来自其 list_date/delist_date：
    参照库没有的票不巡（末尾告警，不静默丢弃）。
  - 缺口判定以参照库日线 volume>0 为「应有 bar」标准：停牌日不算缺口；无参照 CSV 的票本轮跳过。

源坏自动跳过（2026-09-29 新增）:
  - baostock 成功返回但缺口日期无数据（源缺，如 2021-08-24 等历史事故日）→ 日期记入
    m15_kline_ts/_aux/m15_unavailable.json；此后各轮自动跳过（不再重复徒劳查询）。
  - 拉取异常（网络/超时）不记录（下轮自然重试）；--force 忽略记录强制重试全部。
  - 安全阀：单轮新增记录覆盖超阈值（>120 只）视为源头大面积异常 → 拒绝写入跳过表并告警
    （防止把「源暂时挂了」误记为永久跳过）；单票新增日期过多（> MAX_NEW_DATES_PER_CODE）
    只丢弃该票记录并告警，不牵连其余票。

用法:
  python update_m15.py                       # 全市场增量（默认参照 tushare 日线）
  python update_m15.py --daily-ref mix       # 参照 daily_kline_v2（mix_source 管线）
  python update_m15.py --codes 600519,sz.000001
  python update_m15.py --force               # 忽略"源不可得"记录，强制重试
"""
import argparse
import bisect
import json
import os
import queue
import hashlib
import random
from pathlib import Path
import pyarrow as pa
import pyarrow.csv as csv_reader
import pyarrow.compute as pc
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

from AshareData.paths import DAILY_KLINE_TS_DIR, DAILY_KLINE_V2_DIR, M15_KLINE_TS_DIR
from AshareData.utils.exchanges_utils.a_open import get_target_trade_date, get_trade_date_list
from AshareData.utils.log_util import get_logger
from AshareData.utils.read_file_utils import read_last_lines

logger = get_logger('m15更新')

# ==================== 常量 ====================

M15_DIR = M15_KLINE_TS_DIR                  # 共用 m15 库（tushare 与 mix_source 两管线共用）
M15_COLS = ['date', 'time', 'code', 'open', 'high', 'low', 'close', 'volume', 'amount']
FLOOR = '2020-01-02'                        # 库起点（与消费链对齐）
UNAVAIL_F = os.path.join(M15_DIR, '_aux', 'm15_unavailable.json')   # 源不可得跳过表
SINA_KLINE = 'https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData'
SINA_MAX_BARS = 1023             # 新浪单次请求上限（≈64 个交易日的 15 分钟 bar）
SINA_WIN = 62                    # 新浪可回补窗口（交易日数）
BARS_PER_DAY = 16
BS_TIMEOUT = 120                 # baostock 单次查询看门狗（连接半开有卡死前科）
MAX_BS_SEG_TD = 60               # baostock 单段最长交易日数（≈960 根 bar，单次查询秒级）
MAX_NEW_CODES = 120              # 跳过表单轮新增票数安全阀（正常一轮 ~90 只）
MAX_NEW_DATES_PER_CODE = 1800    # 跳过表单票新增日期安全阀（超过全部应覆盖交易日 → 判定链路异常）

_CAL = None
_BS_ON = False                   # baostock 登录态（卡死/断线后强制重登）
_TLS = threading.local()


# ==================== 通用工具 ====================

def _cal():
    """全部交易日（'YYYY-MM-DD' 升序，含已发布的前瞻日期）。"""
    global _CAL
    if _CAL is None:
        _CAL = sorted(f'{d[:4]}-{d[4:6]}-{d[6:8]}' for d in get_trade_date_list())
    return _CAL


def _iso(d):
    d = str(d).strip()
    return f'{d[:4]}-{d[4:6]}-{d[6:8]}' if len(d) == 8 and d.isdigit() else d[:10]


def _d8(x):
    """日期值（'YYYYMMDD' / 'YYYY-MM-DD' / 带 .0 的 float / NaN）→ 'YYYY-MM-DD' 或 NaN。"""
    if x is None:
        return np.nan
    try:
        if pd.isna(x):
            return np.nan
    except (TypeError, ValueError):
        return np.nan
    s = str(x).strip()
    if s.endswith('.0'):
        s = s[:-2]
    s = s.replace('-', '')
    return _iso(s) if (len(s) == 8 and s.isdigit()) else np.nan


def _ts_code(code):
    a, b = code.split('.')
    return f'{b}.{a.upper()}'


def _local(ts_code):
    a, b = ts_code.split('.')
    return f'{b.lower()}.{a}'


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _dur(sec):
    sec = int(sec)
    if sec < 60:
        return f'{sec}s'
    if sec < 3600:
        return f'{sec // 60}m{sec % 60:02d}s'
    return f'{sec // 3600}h{sec % 3600 // 60:02d}m'


def _progress(i, n, t0, tag, extra='', every=500):
    """粗粒度进度：每轮迭代开头调用（i 从 1 起），首尾必打、每 every 只打一行。"""
    if i != 1 and i != n and i % every:
        return
    el = time.time() - t0
    tail = f' ETA {_dur(el / (i - 1) * (n - i + 1))}' if 1 < i < n else ''
    logger.info(f'{tag} {i}/{n}' + (f' {extra}' if extra else '') + f' 已用 {_dur(el)}{tail}')


def _fail(tag, code, err, failed, cap=3):
    """逐票失败（网络/服务等不可避免的缺失）：前 cap 条详列，之后只计数（末尾汇总）。"""
    failed.append(code)
    if len(failed) <= cap:
        logger.warning(f'{tag} {code} 失败: {err}')
    elif len(failed) == cap + 1:
        logger.warning(f'{tag} 失败已超 {cap} 条，后续只计数')


def norm_codes(text):
    """'600519,sz.000001' → ['sh.600519', 'sz.000001']。"""
    out = []
    for tok in re.split(r'[,\s]+', text or ''):
        tok = tok.strip()
        if not tok:
            continue
        if '.' in tok:
            a, b = tok.lower().split('.')
            if a.isdigit():          # '600000.sh' / '600000.SH'
                a, b = b, a
            if a not in ('sh', 'sz', 'bj') or not b.isdigit():
                raise ValueError(f'无法识别代码: {tok}')
            code = f'{a}.{b}'
        elif tok.startswith('6'):
            code = f'sh.{tok}'
        elif tok.startswith(('0', '2', '3')):
            code = f'sz.{tok}'
        else:
            raise ValueError(f'无法识别代码: {tok}')
        out.append(code)
    return sorted(set(out))


# ==================== baostock 直连（m15 老段） ====================

def _bs_ensure_login():
    """baostock 登录（全局一次；卡死/断线后由 _bs_rows 置回 False 强制重登）。"""
    global _BS_ON
    if _BS_ON:
        return
    import baostock as bs
    lg = bs.login()
    if lg.error_code != '0':
        raise RuntimeError(f'baostock 登录失败: {lg.error_msg}')
    _BS_ON = True


def _bs_call(fn, timeout=BS_TIMEOUT):
    """守护线程里跑 baostock 调用：连接半开卡死时超时放弃，不阻塞整轮。返回 (ok, 结果或异常)。"""
    q = queue.Queue(maxsize=1)

    def run():
        try:
            q.put((True, fn()))
        except Exception as e:
            q.put((False, e))

    threading.Thread(target=run, daemon=True).start()
    try:
        return q.get(timeout=timeout)
    except queue.Empty:
        return False, TimeoutError(f'baostock 调用超时>{timeout}s')


def _bs_rows(code, fields, start, end, frequency='d', adjustflag='3', retries=3):
    """baostock 拉一段 K 线（逐段串行；超时看门狗 + 断线重登录重试）。空段返回 []，失败抛异常。"""
    import baostock as bs   # noqa: F401  延迟导入：不用 m15 的环境不需要装 baostock
    global _BS_ON
    last = None
    for attempt in range(retries):
        try:
            _bs_ensure_login()
            ok, rs = _bs_call(lambda: bs.query_history_k_data_plus(
                code, fields, start_date=start, end_date=end,
                frequency=frequency, adjustflag=adjustflag))
            if not ok:
                raise rs
            if rs.error_code != '0':
                raise RuntimeError(rs.error_msg)

            def drain():
                out = []
                while rs.error_code == '0' and rs.next():
                    out.append(rs.get_row_data())
                return out

            ok, rows = _bs_call(drain)
            if not ok:
                raise rows
            return rows
        except Exception as e:
            last = e
            _BS_ON = False                      # 卡死/断线后下一轮强制重登录
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f'{code} {frequency} {start}~{end} 拉取失败: {last}')


# ==================== 更新器 ====================

def _coverage(path):
    """Count dates without materializing any of the price columns in Python."""
    try:
        dates = csv_reader.read_csv(
            path, read_options=csv_reader.ReadOptions(use_threads=False),
            convert_options=csv_reader.ConvertOptions(include_columns=['date'],
                                                     column_types={'date': pa.string()}))['date']
        counts = pc.value_counts(dates)
        return set(pc.filter(counts.field('values'), pc.greater_equal(
            counts.field('counts'), BARS_PER_DAY)).to_pylist())
    except pa.ArrowInvalid:
        counts = pd.read_csv(path, usecols=['date'], dtype={'date': str})['date'].value_counts()
        return set(counts.index[counts >= BARS_PER_DAY])


def _version(path):
    try:
        st = os.stat(path)
        return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]
    except FileNotFoundError:
        return None


class M15Updater:
    """共用 m15 更新器：新浪窗内补 / baostock 老段，缺口最小请求 + 源缺自动跳过。"""

    def __init__(self, force=False, daily_ref='tushare', c1430=False):
        self.force = force                  # 忽略"源不可得"跳过记录，强制重试
        self.c1430 = bool(c1430)            # 盘中 1430 口径：目标日=今天（14:30 后），今天视作应覆盖成交日
        self.ts_dir = DAILY_KLINE_TS_DIR if daily_ref == 'tushare' else DAILY_KLINE_V2_DIR
        self.meta_f = os.path.join(self.ts_dir, '_aux', 'meta_tickers.parquet')
        self.unavail = self._load_unavail()
        self.new_unavail = {}               # 本轮新增（提交时合并落盘）
        self.no_ref = []                    # 日线参照库缺文件的票（本轮跳过，末尾告警）
        self._meta_df = None
        self._tgt = None
        self.calendar_id = hashlib.sha256(repr(_cal()).encode()).hexdigest()
        self.plan_file = Path(M15_DIR, '_aux', f'complete_{daily_ref}.json')
        try:
            self.complete = json.loads(self.plan_file.read_bytes())
        except (OSError, ValueError):
            self.complete = {}

    # ------------------------------------------------------------------
    # 源缺跳过表
    # ------------------------------------------------------------------

    @staticmethod
    def _load_unavail():
        if os.path.exists(UNAVAIL_F):
            try:
                return json.load(open(UNAVAIL_F, encoding='utf-8'))
            except Exception as e:
                logger.warning(f'[m15] 跳过表读取失败（按空处理）: {e}')
        return {}

    def _commit_unavail(self):
        """本轮新增的「源缺」日期合并写入跳过表（带大面积异常安全阀）。"""
        new = self.new_unavail
        if not new:
            return
        over = {c: len(ds) for c, ds in new.items() if len(ds) > MAX_NEW_DATES_PER_CODE}
        if over:
            logger.warning(f'[m15] {len(over)} 只单票新增源缺日期超阈值 {MAX_NEW_DATES_PER_CODE}'
                           f'（{", ".join(f"{c}:{n}" for c, n in list(over.items())[:5])}'
                           f'{" …" if len(over) > 5 else ""}）——该票记录丢弃、下轮重试，其余票正常记录')
            new = {c: ds for c, ds in new.items() if c not in over}
        if len(new) > MAX_NEW_CODES:
            logger.warning(f'[m15] 疑似数据源大面积异常（本轮新增源缺 {len(new)} 只 超阈值 '
                           f'{MAX_NEW_CODES} 只）——暂不写入跳过表，下轮自动重试')
            return
        if not new:
            return
        n_dates = sum(len(v) for v in new.values())
        for c, ds in new.items():
            self.unavail.setdefault(c, {}).update(ds)
        os.makedirs(os.path.dirname(UNAVAIL_F), exist_ok=True)
        json.dump(self.unavail, open(UNAVAIL_F, 'w', encoding='utf-8'), ensure_ascii=False, indent=0)
        logger.info(f'[m15] 跳过表更新：本轮新增 {len(new)} 只/{n_dates} 个源缺日期（累计 {len(self.unavail)} 只）')

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def update_m15(self, codes=None):
        """15 分钟线（不复权原值）：按缺口日期分流——新浪窗内（并发）/ 窗外老段（baostock，分段落盘续传）。

        源缺自动跳过：baostock 成功返回但缺口日期无数据 → 记入跳过表，此后各轮不再请求。
        """
        codes = self._codes(codes)
        cal = _cal()
        sina, bs_plan, failed = {}, [], []
        n_skipped = 0
        for code, plan in self._plans(codes, cal, failed):
            if plan is None:
                if code in self.unavail and not self.force:
                    n_skipped += 1
                continue
            sp, segs = plan
            if sp is not None:
                sina[code] = sp
            if segs:
                bs_plan.append((code, segs))
        if not self.c1430 and not self.force:
            self.plan_file.parent.mkdir(exist_ok=True, parents=True)
            tmp = self.plan_file.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(self.complete))
            tmp.replace(self.plan_file)
        n_seg = sum(len(s) for _, s in bs_plan)
        if self.no_ref:
            logger.warning(f'[m15] {len(self.no_ref)} 只在日线参照库（{os.path.basename(self.ts_dir)}）无 CSV '
                           f'→ 本轮不巡缺口（缺口=日线 volume>0 且有成交日）: '
                           f'{", ".join(self.no_ref[:10])}{" …" if len(self.no_ref) > 10 else ""}')
        logger.info(f'[m15] 新浪 {len(sina)} 只 / baostock {len(bs_plan)} 只（{n_seg} 段）'
                    + (f'（跳过表命中 {n_skipped} 只）' if n_skipped else '')
                    + ('（baostock 单线程慢扫、逐段落盘续传，可 --codes 分批）' if bs_plan else ''))
        rows_by_code = {}
        written, done, t0 = set(), 0, time.time()
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(self._fetch_m15, c, dl): (c, fm) for c, (dl, fm) in sina.items()}
            for f in as_completed(futs):
                done += 1
                c, fm = futs[f]
                _progress(done, len(futs), t0, '[m15] 新浪', f'已得 {len(rows_by_code)} 失败 {len(failed)}')
                try:
                    rows_by_code[c] = (f.result(), fm)
                except Exception as e:
                    _fail('[m15]', c, e, failed)
        receipts = {}
        for code, (rows, fm) in rows_by_code.items():
            if rows is None or rows.empty:
                continue
            path = os.path.join(M15_DIR, code+'.csv')
            if self.c1430 and not self.force:
                rows = rows[rows.date == self._target_date()].reset_index(drop=True)
                if rows.empty:
                    continue
            before = _version(path) if self.c1430 else None
            if self._m15_upsert(code, rows, force_merge=fm):
                written.add(code)
                if self.c1430 and not fm and before and not self.force:
                    receipts[code] = [before, _version(path)]
        if receipts:
            root = Path(M15_DIR, '_aux')
            root.mkdir(parents=True, exist_ok=True)
            tmp = root / f'append_{os.getpid()}.tmp'
            tmp.write_text(json.dumps(receipts))
            tmp.replace(root/'append_1430.json')
        t0, seg_i, today = time.time(), 0, pd.Timestamp.now().strftime('%Y-%m-%d')
        for i, (code, segs) in enumerate(bs_plan, 1):
            for start, end, seg_miss in segs:
                seg_i += 1
                try:
                    rows = self._fetch_m15_bs(code, start, end)
                    got = set(rows['date']) if len(rows) else set()
                    lack = sorted(seg_miss - got)
                    if lack:
                        self.new_unavail.setdefault(code, {})
                        for d in lack:
                            self.new_unavail[code][d] = today     # 源缺：记录并跳过后续轮次
                    if len(rows):
                        rows = rows[[d in seg_miss for d in rows['date']]]
                        if self._m15_upsert(code, rows, force_merge=True):
                            written.add(code)
                except Exception as e:
                    _fail('[m15]', code, e, failed)                # 异常不记录（下轮自然重试）
            _progress(i, len(bs_plan), t0, '[m15] baostock',
                      f'段 {seg_i}/{n_seg} 已写 {len(written)} 失败 {len(failed)}', every=2)
        self._commit_unavail()
        if self.unavail:
            n_dates = sum(len(v) for v in self.unavail.values())
            logger.info(f'[m15] 源缺跳过表：累计 {len(self.unavail)} 只 / {n_dates} 个日期（--force 可强制重试）')
        logger.info(f'[m15] 更新 {len(written)}/{len(codes)} 只，失败 {len(failed)} 只（重跑续传）')

    # ==================== 内部：边界判定 ====================

    def _codes(self, codes=None):
        if codes:
            return sorted(codes)
        m = self._meta()
        out = []
        for ts in m.index:
            c = _local(ts)
            s, e = self._start_of(c), self._end_of(c)
            has = os.path.exists(os.path.join(self.ts_dir, f'{c}.csv'))
            if s is None and not has:
                continue                             # 未上市/预留码（名单无上市日）：不要求
            if s is not None and s > e and not has:
                continue                             # 上市晚于目标日 或 退市早于库起点
            out.append(c)
        if not out and not os.path.exists(self.ts_dir):
            logger.warning(f'票池为空（{self.ts_dir} 尚无数据）')
        return sorted(out)

    def _meta(self):
        if self._meta_df is None:
            if not os.path.exists(self.meta_f):
                raise RuntimeError(f'缺少名单（{self.meta_f}）——先跑一次对应管线的日K run 生成 meta')
            df = pd.read_parquet(self.meta_f)
            if 'ts_code' not in df.columns and 'thscode' in df.columns:
                df = df.rename(columns={'thscode': 'ts_code'})   # v2(扶摇) meta 兼容
            self._meta_df = df.set_index('ts_code')
        return self._meta_df

    def _row(self, code):
        m = self._meta()
        ts = _ts_code(code)
        return m.loc[ts] if ts in m.index else None

    def _start_of(self, code):
        """该票应覆盖的首个交易日 = max(库起点, 上市日)；无上市日 → None。"""
        r = self._row(code)
        ld = _d8(r.get('list_date')) if r is not None else np.nan
        return max(FLOOR, ld) if isinstance(ld, str) else None

    def _end_of(self, code):
        """该票应覆盖的最后交易日 = min(目标日, 退市日)；无退市日 → 目标日。"""
        r = self._row(code)
        dd = _d8(r.get('delist_date')) if r is not None else np.nan
        return min(self._target_date(), dd) if isinstance(dd, str) else self._target_date()

    def _target_date(self):
        if self._tgt is None:
            t = get_target_trade_date(c1430=self.c1430)
            self._tgt = pd.to_datetime(t).strftime('%Y-%m-%d') if t else pd.Timestamp.now().strftime('%Y-%m-%d')
        return self._tgt

    # ==================== 内部：m15（新浪补缺口 / baostock 老段） ====================

    def _plans(self, codes, cal, failed):
        # Initialize shared metadata before worker reads. Preserve source order.
        self._meta()
        self._target_date()
        with ThreadPoolExecutor(max_workers=5) as pool:
            work = [(code, pool.submit(self._plan_m15, code, cal, self._end_of(code)))
                    for code in codes]
            for code, future in work:
                try:
                    plan = future.result()
                except Exception as exc:
                    _fail('[m15]', code, exc, failed)
                    continue
                yield code, plan

    def _plan_m15(self, code, cal, end_td):
        """该票 m15 缺口计划 → (新浪计划, baostock 分段) / None（已齐）。

        新浪计划 (datalen, force_merge)：只覆盖新浪窗内的缺口（快、可并发）；
        baostock 分段 [(start, end, miss_set), ...]：窗外的老缺口按缺口日期切小段，
        每段只覆盖真正缺的日期（禁止用「最早~最晚缺口」整段拉，否则 1~3 天的零星缺口
        会把中间已入库的年份全拉一遍，单请求跨度可到数年 → 卡死/超时）。

        已记入"源缺跳过表"的日期直接剔除（--force 时忽略）。
        只要求「真成交日」（日线 volume>0）的分钟 bar：停牌日没有任何源的 bar，不算缺口。
        """
        dp = os.path.join(self.ts_dir, f'{code}.csv')
        if not os.path.exists(dp):
            # 缺口判定依赖日线参照库（volume>0 = 应有 bar）：缺参照就无法区分停牌日 → 不巡，末尾告警
            self.no_ref.append(code)
            return None
        path = os.path.join(M15_DIR, f'{code}.csv')
        if self.c1430 and not self.force:
            # Intraday only needs today's snapshot. Historical repairs stay in
            # the closing pass. Require the actual 14:30 slot, not a row count.
            target = self._target_date()
            if end_td < target or (self._start_of(code) or FLOOR) > target:
                return None
            slots = set()
            for line in read_last_lines(path, n_lines=32):
                fields = line.split(',', 2)
                if fields[0] == target and len(fields) == 3:
                    t = int(fields[1][8:12] if len(fields[1]) > 4 else fields[1])
                    if t <= 1430:
                        slots.add(t)
            from AshareData.datautils.dataloaders.feature_build.c1430_features import PM_SLOTS
            if slots == set(PM_SLOTS):
                return None
            # A contiguous prefix can be extended. An interior gap needs a
            # merge even if the final 14:30 bar has not arrived yet.
            merge = slots != set(PM_SLOTS[:len(slots)])
            return (2 * BARS_PER_DAY, merge), []
        token = [_version(dp), _version(path), self._start_of(code), end_td, BARS_PER_DAY,
                 self.calendar_id]
        cacheable = not self.c1430 and not self.force
        if cacheable and self.complete.get(code) == token:
            return None
        dd = pd.read_csv(dp, usecols=['date', 'volume'], dtype={'date': str})
        expect = set(dd.loc[pd.to_numeric(dd['volume'], errors='coerce') > 0, 'date'])
        if self.c1430:
            # 盘中 1430：今天日K源未入库但已在成交 ⇒ 视作应覆盖日（bar 截至 1430）
            expect.add(self._target_date())
        have = _coverage(path) if os.path.exists(path) else set()
        lo = self._start_of(code) or (min(have) if have else FLOOR)
        i0 = bisect.bisect_left(cal, lo)
        i_end = bisect.bisect_left(cal, end_td)
        miss = [d for d in cal[i0:i_end + 1] if d in expect and d not in have]
        if not miss:
            if cacheable:
                self.complete[code] = token
            return None
        if not self.force and code in self.unavail:
            skip = self.unavail[code]
            miss = [d for d in miss if d not in skip]
            if not miss:
                return None
        # 新浪只给「最近 N 根 bar」，窗口必须锚在最新交易日（而非该票 end_td）：退市票的老窗口
        # 早已超出新浪可回溯范围，交给 baostock
        i_now = bisect.bisect_left(cal, self._target_date())
        cut = cal[max(0, i_now - SINA_WIN)]      # 新浪可回补窗口起点（含）
        recent = [d for d in miss if d >= cut]
        old = [d for d in miss if d < cut]
        sina = None
        if recent:
            datalen = min(SINA_MAX_BARS, (i_now - bisect.bisect_left(cal, recent[0]) + 1) * BARS_PER_DAY + BARS_PER_DAY)
            sina = (datalen, bool(have) and min(recent) <= max(have))   # 缺口中段→合并；仅尾部→追加
        return sina, self._bs_segments(old, cal)

    @staticmethod
    def _bs_segments(dates, cal):
        """老缺口交易日 → baostock 小段：段内相邻缺口归并（一次请求），单段跨度 ≤ MAX_BS_SEG_TD 交易日。

        零星缺口（多为源缺/事故日）因此各自成段，只查那几天而不是整段年份。
        """
        segs, k = [], 0
        while k < len(dates):
            a = bisect.bisect_left(cal, dates[k])
            m = k
            while m + 1 < len(dates) and bisect.bisect_left(cal, dates[m + 1]) - a < MAX_BS_SEG_TD:
                m += 1
            part = dates[k:m + 1]
            segs.append((part[0], part[-1], set(part)))
            k = m + 1
        return segs

    def _fetch_m15(self, code, datalen):
        sym = code.replace('.', '')
        s = getattr(_TLS, 'sina', None)
        if s is None:
            s = _TLS.sina = requests.Session()
            s.headers['User-Agent'] = 'Mozilla/5.0'
        last = None
        for _ in range(3):
            try:
                r = s.get(SINA_KLINE, params={'symbol': sym, 'scale': '15', 'ma': 'no', 'datalen': str(datalen)},
                          timeout=10)
                arr = json.loads(r.text.strip())
                if not isinstance(arr, list) or not arr:
                    return pd.DataFrame()
                rows = [{'date': it['day'][:10],
                         'time': int(it['day'][11:13]) * 100 + int(it['day'][14:16]),
                         'open': float(it['open']), 'high': float(it['high']), 'low': float(it['low']),
                         'close': float(it['close']), 'volume': int(float(it['volume'])),
                         'amount': float(it['amount'])} for it in arr]
                time.sleep(random.uniform(0.02, 0.06))
                return pd.DataFrame(rows)
            except Exception as e:
                last = e
                time.sleep(random.uniform(0.5, 1.5))
        raise last

    def _fetch_m15_bs(self, code, start, end):
        """baostock 15 分钟一段（不复权 adjustflag='3'，与新浪同口径）→ 与新浪同构的行帧（time=HHMM 整数）。"""
        rows = _bs_rows(code, 'date,time,open,high,low,close,volume,amount', start, end,
                        frequency='15', adjustflag='3')
        out = [{'date': r[0], 'time': int(r[1][8:12]),
                'open': _num(r[2]), 'high': _num(r[3]), 'low': _num(r[4]),
                'close': _num(r[5]), 'volume': _num(r[6]), 'amount': _num(r[7])}
               for r in rows if _num(r[5]) is not None]
        return pd.DataFrame(out)

    def _m15_upsert(self, code, rows, force_merge=False):
        path = os.path.join(M15_DIR, f'{code}.csv')
        os.makedirs(M15_DIR, exist_ok=True)   # to_csv 不会建父目录；空库首跑否则 OSError
        if not os.path.exists(path):
            rows.insert(1, 'code', code)
            rows[M15_COLS].to_csv(path, index=False)
            return True
        tail = read_last_lines(path, n_lines=1)
        last = tail[-1].split(',') if tail else None
        last_dt = (last[0], int(last[1])) if last and len(last) >= 2 else None
        new_rows = rows if last_dt is None else rows[[(r.date, r.time) > last_dt for r in rows.itertuples()]]
        if len(new_rows) == 0 and not force_merge:
            return False
        if not force_merge and list(new_rows.index) == list(range(len(rows) - len(new_rows), len(rows))):
            out = new_rows.copy()   # 抓取窗与本地衔接（新区间=连续后缀）→ 直接追加
            out.insert(1, 'code', code)
            out[M15_COLS].to_csv(path, mode='a', header=False, index=False)
            return True
        old = pd.read_csv(path, dtype={'date': str})
        m = pd.concat([old, rows.assign(code=code)], ignore_index=True)
        m = m.drop_duplicates(['date', 'time'], keep='last').sort_values(['date', 'time'])
        m[M15_COLS].to_csv(path, index=False)
        return True


def main():
    ap = argparse.ArgumentParser(description='共用 m15 更新器（新浪+baostock；两套日K管线共用同一份 m15 库）')
    ap.add_argument('--codes', default='', help='逗号分隔，如 600519,sz.000001（缺省=全市场沪深）')
    ap.add_argument('--daily-ref', default='tushare', choices=['tushare', 'mix'],
                    help='缺口参照日线库：tushare（daily_kline_ts，默认）/ mix（daily_kline_v2）')
    ap.add_argument('--force', action='store_true', help='忽略"源不可得"跳过记录，强制重试')
    ap.add_argument('--c1430', action='store_true',
                    help='盘中 1430 口径：目标日=今天（14:30~15:00），今天视作应覆盖成交日')
    a = ap.parse_args()
    try:
        codes = norm_codes(a.codes) if a.codes else None
        M15Updater(force=a.force, daily_ref=a.daily_ref, c1430=a.c1430).update_m15(codes)
    except Exception as e:
        logger.error(f'fatal: {type(e).__name__}: {e}')
        sys.exit(1)


if __name__ == '__main__':
    main()
