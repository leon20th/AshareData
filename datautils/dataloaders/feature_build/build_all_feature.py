from AshareData.paths import BASE_FEATURE_DIR
from AshareData.utils.exchanges_utils.stock_utils import get_code_list
from AshareData.datautils.dataloaders.feature_build.model_ready import (
    PAGE_SIZE, part_path, part_glob, code_dir, full_cols, save_manifest)

from pathlib import Path
from AshareData.datautils.dataloaders.feature_build import build_cache as cache, update_c1430 as intraday
from AshareData.datautils.dataloaders.feature_build.feature_calc import read_kline, _daily_reader
import glob
import json
import os
import numpy as np
import tqdm
from datetime import datetime

from AshareData.datautils.dataloaders.feature_build.feature_calc import (
    build_merged_feature,
    KLINE_DIRS,
    PARQUET_NUM_SCHEMA,
)
from AshareData.datautils.dataloaders.feature_build.extra_features import (
    build_updown_limit_feature,
    publish_updown_npy,
    build_market_features,
    build_pct_cross_rank,
    build_longhu_feature
)
from AshareData.datautils.dataloaders.feature_build.kpl_features import (
    build_kpl_features
)
from AshareData.datautils.dataloaders.feature_build.vp15_rank import (
    build as build_vp15_rank
)
from AshareData.datautils.dataloaders.feature_build.kpl_entities import (
    build as build_kpl_entities
)
from AshareData.datautils.dataloaders.feature_build.stock_traits import (
    build as build_stock_traits
)
from AshareData.datautils.dataloaders.feature_build.index_daily import (
    build_index_daily)
from AshareData.datautils.dataloaders.feature_build.update_c1430 import (
    c1430_sync_code, finish_key_tables, lim_up_for)

FeatDIR = BASE_FEATURE_DIR
os.makedirs(FeatDIR, exist_ok=True)


def _write_pages(code, df, rebuild=False):
    """df → 分页 npy（全字段数值列、按交易日升序、float32，NaN 原样保留）。

    封存页只读不动（rebuild 或缺失才写）；尾页恒写（每日增量/回卷都在尾页内）；
    多余尾页删除。返回本票全字段列序。
    """
    full_cols_now = [c for c in sorted(df.columns) if c not in ("date", "code")]
    x = df.sort_values("trade_date_idx", kind="stable")[full_cols_now].to_numpy(dtype=np.float32)
    n = x.shape[0]
    n_pages = (n + PAGE_SIZE - 1) // PAGE_SIZE if n else 0
    os.makedirs(code_dir(code), exist_ok=True)
    old_parts = sorted(glob.glob(part_glob(code)))
    old_tail = int(os.path.basename(old_parts[-1])[5:-4]) if old_parts else -1
    for k in range(max(0, n_pages - 1)):
        target = part_path(code, k)
        # 封存页只在「存在且满页」时跳过：旧尾页变封存页时行数<PAGE_SIZE，
        # 不补写会让新尾页从页界开始写、中间行永久丢失（2026-12-04 丢行事故）。
        ok = (os.path.exists(target)
              and np.load(target, mmap_mode='r').shape[0] == PAGE_SIZE)
        # 满尾页也可能被修订；新增下一页前必须写入最新内容，再转为封存页。
        if rebuild or not ok or k == old_tail:
            tmp = f"{target}.tmp{os.getpid()}.npy"
            np.save(tmp, x[k * PAGE_SIZE:(k + 1) * PAGE_SIZE])
            os.replace(tmp, target)
    if n_pages:
        target = part_path(code, n_pages - 1)
        tmp = f"{target}.tmp{os.getpid()}.npy"
        np.save(tmp, x[(n_pages - 1) * PAGE_SIZE:])
        os.replace(tmp, target)
    for p in glob.glob(part_glob(code)):
        try:
            k = int(os.path.splitext(os.path.basename(p))[0].split("_")[1])
        except (ValueError, IndexError):
            continue
        if k >= n_pages:
            os.remove(p)
    return full_cols_now


def process_feature(codes, rebuild=False, lim_up=None):
    """构建特征。codes 可以是单个 code 字符串或列表。

    lim_up=该票 (lg, up_row) 源表切片（lim_up_for，仅单 code 模式）；
    批量路径必传（父进程建一次分发，worker 不得各自 _lim_up()）。
    """
    if isinstance(codes, str):
        codes = [codes]
    latest_date, built, first_full_cols = '00000000', 0, None
    ud_rows, tdi_min, fresh = [], None, {}
    for code in codes:
        if not os.path.exists(f'{KLINE_DIRS["daily"]}/{code}.csv'):
            continue
        # Seed recursive indicators from the true start. A fixed 100-bar warmup
        # cannot reproduce historical EMA/Wilder values after a revision.
        frames = (read_kline('daily', code), read_kline('m15', code))
        df, force = build_merged_feature(code, True, frames=frames)
        if df is None or df.empty:
            continue
        # Very young stocks may have no bars for some slots.
        for col in intraday._stored_cols(intraday.KLINE1430_DIR):
            if col not in df and col.startswith('m15_'):
                df[col] = np.nan
        # 按固定 schema 统一数值类型，避免 NaN 导致 int/float 不一致
        for col, dtype in PARQUET_NUM_SCHEMA.items():
            if col in df.columns:
                df[col] = df[col].astype(dtype)
        # schema 未覆盖的 int 列也统一转 float64
        for col in df.columns:
            if col not in PARQUET_NUM_SCHEMA and df[col].dtype in ('int64', 'Int64'):
                df[col] = df[col].astype('float64')
        # 变更股票整段递推，覆盖历史修订并同步 14:30 行。
        fc = _write_pages(code, df, rebuild or force)
        _ud, _t0 = c1430_sync_code(code, df, lim_up, rebuild or force, frames=frames, fresh=fresh)
        ud_rows.extend(_ud)
        if _t0 >= 0:
            tdi_min = _t0 if tdi_min is None else min(tdi_min, _t0)
        if first_full_cols is None:
            first_full_cols = fc
        d = df['date'].max()
        if d > latest_date:
            latest_date = d
        built += 1
    return dict(
        stock_count=built,
        latest_date=latest_date,
        full_cols=first_full_cols,
        fresh=fresh, ud=ud_rows,
        tdi_min=tdi_min,
    )


def build_base_feature(codes=None, workers=16, rebuild=False):
    _daily_reader()
    market = codes is None
    codes = [c for c in (get_code_list() if market else codes)
             if os.path.isfile(os.path.join(KLINE_DIRS['daily'], c + '.csv'))]
    checkpoint = Path(FeatDIR) / 'daily_state.json'
    shared = [cache.base_version(), cache.snapshot([intraday.LIMIT_PQ, intraday.UPDOWN_PQ,
              Path(intraday.KLINE1430_DIR)/'columns.json']), KLINE_DIRS['daily']]
    def sources(c):
        return [cache.stamp(Path(root)/(c+'.csv')) for root in
                (KLINE_DIRS['daily'], KLINE_DIRS['m15'], intraday.DAILY_KLINE_TS_DIR)]
    def pages(c):
        return cache.snapshot(p for root in (intraday.KLINE_DIR, intraday.KLINE1430_DIR)
                              for p in Path(root,c).glob('part_*.npy'))
    def tables():
        return cache.snapshot([Path(intraday.KLINE_DIR)/'columns.json',
                               *(Path(intraday.ROOT, name, f) for name in
                                 ('market_c1430','updown_c1430') for f in ('keys.npy','vals.npy','meta.json'))])
    prior = cache.load(checkpoint) if market and not rebuild else {}
    valid = prior.get('shared') == shared and prior.get('tables') == tables()
    old = prior.get('stocks', {}) if valid else {}
    current = {c: sources(c) for c in codes}
    state = {c: old[c] for c in codes if c in old and old[c][0] == current[c]
             and old[c][1] == pages(c)}
    pending = [c for c in codes if c not in state]
    print(f'[base] changed={len(pending)} unchanged={len(state)}', flush=True)
    meta_path = Path(FeatDIR, 'meta.json')
    if not pending and market and state and set(old) == set(state) and meta_path.exists():
        meta = cache.load(meta_path)
        if meta.get('stock_count') == len(state) and meta.get('latest_date') == max(x[2] for x in state.values()):
            return meta
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from AshareData.utils.exchanges_utils import stock_utils
    latest_date, built, full_cols_built = '00000000', 0, None
    ud_all, tdi_min, fresh = [], None, {}
    # 预热进程级全表缓存后 fork：worker 经 COW 共享同一份，避免 16× 复制
    # （stock_utils._limit_table 单进程 +1.4G、_lim_up +0.9G，曾打爆 31G 整机）
    if market:
        checkpoint.unlink(missing_ok=True)
    stock_utils._limit_table()
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=mp.get_context('fork')) as pool:
        # lim_up_for(c) 在父进程求值：源表切片随任务分发，worker 不各自缓存全市场表
        futs = {pool.submit(process_feature, c, rebuild, lim_up_for(c)): c for c in pending}
        for fut in tqdm.tqdm(as_completed(futs), total=len(futs), desc='build_all'):
            r = fut.result()
            c = futs[fut]
            if r['stock_count']:
                if sources(c) != current[c]:
                    raise RuntimeError(f'{c} source changed while building')
                state[c] = [current[c], pages(c), r['latest_date']]
            built += r['stock_count']
            if r['latest_date'] > latest_date:
                latest_date = r['latest_date']
            if full_cols_built is None and r['full_cols']:
                full_cols_built = r['full_cols']
            fresh.update(r['fresh'])
            ud_all.extend(r.get('ud') or [])
            if r.get('tdi_min') is not None:
                tdi_min = r['tdi_min'] if tdi_min is None else min(tdi_min, r['tdi_min'])
    print(f'[build_all] 按完整历史计算 {built} 票')
    # 替换有变更股票的历史稀疏键，避免修订后已消失的涨跌停残留。
    if tdi_min is not None:
        replaced = [stock_utils.get_code_idx(c) for c in pending]
        print(f'[build_all] c1430 键表: {finish_key_tables(ud_all, tdi_min, replaced, fresh)}')
    # manifest：全字段列序（列集变化自动覆盖，dataloader 按名映射）
    if full_cols_built:
        try:
            _old = full_cols()
            if _old != full_cols_built:
                print(f'[build_all] 全字段列集变化: {len(_old)} → {len(full_cols_built)} 列')
        except FileNotFoundError:
            pass
        save_manifest(full_cols_built)
    if state:
        built = len(state)
        latest_date = max(row[2] for row in state.values())
    if not full_cols_built:
        full_cols_built = full_cols()
    schema = {c: 'float32' for c in (full_cols_built or [])}
    schema['date'] = 'string'
    schema['code'] = 'string'
    meta = {'build_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'stock_count': built, 'latest_date': latest_date,
            'schema': schema}
    with open(f'{FeatDIR}/meta.json', 'w') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    if market:
        cache.save(checkpoint, dict(shared=shared, stocks=state, tables=tables()))
    return meta


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='特征构建（base_feature 增量；--rebuild 全史重建）')
    ap.add_argument('--rebuild', action='store_true', help='base_feature 全量重建（读时复权源，已存在 parquet 一并重算）')
    ap.add_argument('--daily-source', default='', choices=['', 'tushare', 'mix'],
                    help='日K读口管线（默认按环境变量 ASHARE_DAILY_SOURCE / tushare）')
    a = ap.parse_args()
    if a.daily_source:
        os.environ['ASHARE_DAILY_SOURCE'] = a.daily_source
    cache.timed(build_updown_limit_feature, update=True)
    cache.timed(build_base_feature, rebuild=a.rebuild)
    cache.timed(publish_updown_npy)                # 涨跌停 → loader_npy/updown 键表（parquet 仍是 UI/决策源）
    cache.derived('market', lambda: build_market_features(update=True, force_rebuild=True), a.rebuild)
    cache.timed(build_index_daily)                 # 三大指数日线 → loader_npy/index_daily
    # （富瑶近5年 + baostock 回填；无新交易日秒退）
    cache.derived('pct_rank', lambda: build_pct_cross_rank(update=True, force_rebuild=True), a.rebuild)  # 依赖 base_feature，须在其后
    cache.timed(build_longhu_feature, update=True)
    cache.derived('traits', build_stock_traits, a.rebuild)                # 股性 traits 14 列（全量重建 ~10s；依赖 base_feature/updown/market）
    cache.derived('vp15', build_vp15_rank, a.rebuild)                   # vp15 排名特征（15 日量价积分截面排名；vp15_score/vp15_rank → vp15 键表）
    cache.timed(build_kpl_features, update=True)     # 开盘啦事件结构（依赖 scrap_kaipanla 产物）
    cache.timed(build_kpl_entities)                # KPL 题材实体化（实体/别名/成员/复核 四件套，秒级）
    # 涨跌停事件展示特征（updown×kpl join + 原因分解）→ limit_events.parquet，
    # 供 Lushan 直读渲染（全量秒级；失败不阻断）
    try:
        from AshareData.datautils.dataloaders.feature_build.limit_events import (
            build_limit_events_feature)
        cache.timed(build_limit_events_feature)
    except Exception as exc:
        print(f'[limit_events] 展示特征更新跳过: {exc}')
    # KPL 细分/行级两阶段 AI 映射增量（无新数据秒退；API 不可用自动跳过不阻断；
    # 有新映射才重建实体）
    try:
        from AshareData.datautils.dataloaders.feature_build.kpl_segment_map_ai import (
            update as kpl_segmap_update)
        if cache.timed(kpl_segmap_update):
            cache.timed(build_kpl_entities)
    except Exception as exc:
        print(f'[kpl] 细分/行级映射更新跳过: {exc}')
    # KPL 涨停原因嵌入 + 冻结 PCA16 → event_feat 列 kpe_*（增量；无新事件秒退；
    # GPU 忙自动退 CPU；失败不阻断）
    try:
        from AshareData.datautils.dataloaders.feature_build.kpl_reason_emb import (
            update as kpl_reason_emb_update)
        cache.timed(kpl_reason_emb_update)
    except Exception as exc:
        print(f'[kpl] 原因嵌入更新跳过: {exc}')
    # 热门图题材波状态链（first_date→通道表→事件表→4×4 因果状态→波表）：
    # 题材池 tab「今天有波」的每日口径依赖；全量重算、因果构造、历史行逐位不变。
    try:
        from AshareData.datautils.dataloaders.feature_build.theme_wave_build import (
            update as theme_wave_state_update)
        cache.derived('waves', theme_wave_state_update, a.rebuild)
    except Exception as exc:
        print(f'[hotmap] 题材波状态链更新失败: {exc}')
    # 巨潮公告标题嵌入 → 格子级 768 维表（ann_index.npy + ann_emb.f16.npy +
    # ann_emb_raw.f16.npy，三件同批原子生成，2026-12-02）：
    # 增量（标题级嵌入缓存命中则不重编码）；失败不阻断
    try:
        from AshareData.datautils.dataloaders.feature_build.ann_emb import (
            update as ann_emb_update)
        cache.derived('ann', lambda: ann_emb_update(force=True), a.rebuild)
    except Exception as exc:
        print(f'[ann] 公告嵌入更新跳过: {exc}')
    # 新闻快讯标签计数特征 → news_features.parquet（东财 7x24 + 财联社；全量重建 ~8s；
    # 原始快讯缺失则跳过，不阻断）
    try:
        from AshareData.datautils.dataloaders.feature_build.news_features import (
            build_news_features)
        cache.derived('news', lambda: build_news_features(force_rebuild=True), a.rebuild)
    except Exception as exc:
        print(f'[news] 新闻特征更新跳过: {exc}')
    try:
        from AshareData.datautils.dataloaders.feature_build.event_features import build_event_features
        cache.timed(build_event_features)
    except Exception as exc:
        print(f"[events] 事件特征更新跳过: {exc}")
