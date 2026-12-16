"""展示口径 v2_daily：全部归属、跌停续池、五日容忍；每个存续日落行。"""
from pathlib import Path
from collections import deque
import json
import os
import uuid
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
import numpy as np
import pandas as pd

OUT = Path('/data/TradingMan/agent_scratch/hot_map_20261022')


def build_pool(entity, entrants, channels, amounts, market, first, last, tol=5):
    rows, positions, shares = [], [], []
    pool, previous, transitions = {}, {}, deque(maxlen=5)
    start = None
    gap = peak = decay = episode = 0
    previous_peak = 0
    for day in range(first, last + 1):
        incoming = set(entrants.get(day, ()))
        daily = channels.get(day, {})
        falling = {c for c in pool if daily.get(c, (3, 0))[0] == 1}
        if incoming or falling:
            if start is None:
                start = day
                episode += 1
                transitions.clear()
                previous = {}
            gap = 0
        elif start is not None:
            gap += 1
            if gap > tol:
                previous_peak = peak
                start, pool, previous = None, {}, {}
                peak = decay = 0
                transitions.clear()
        if start is None:
            continue
        new = incoming - pool.keys()
        pool.update({c: day for c in new})
        current = {c: daily.get(c, (3, 0))[0] for c in pool}
        transition = np.zeros((4, 4))
        for code in previous.keys() & current.keys():
            transition[previous[code], current[code]] += 1
        transitions.append(transition)
        counts = sum(transitions, np.zeros((4, 4)))
        matrix = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        peak = max(peak, len(incoming))
        decay = decay + 1 if len(incoming) <= max(1, peak // 10) else 0
        was_active = {c for c, ch in previous.items() if ch < 3}
        retained = sum(current.get(c, 3) < 3 for c in was_active)
        row = dict(entity_id=entity, tdi=day, w_age=day-start+1, w_peak=peak,
                   w_ratio=len(incoming)/max(peak, 1), w_pool=len(pool), w_decay=decay,
                   w_idx=episode, w_prevpeak=previous_peak,
                   w_retain=retained/len(was_active) if was_active else 0,
                   w_newshare=len(new)/max(len(pool), 1), w_gap=gap,
                   event_count=len(incoming), limit_down_count=len(falling), wave_start=start,
                   continuation='event' if incoming else 'limit_down' if falling else 'quiet')
        row.update({f'm{i}{j}': matrix[i,j] for i in range(4) for j in range(4)})
        rows.append(row)
        max_board = max((daily.get(c, (3, 0))[1] for c in pool if current[c] == 0), default=0)
        for code, entered in pool.items():
            ch, board = daily.get(code, (3, 0))
            positions.append(dict(entity_id=entity, tdi=day, code=code, p_in_pool=1,
                p_days_in=day-entered, p_is_new=int(code in new), p_lu=int(ch==0),
                p_ld=int(ch==1), p_br=int(ch==2), p_board=board,
                p_is_leader=int(ch==0 and board==max_board)))
        observed = [amounts.get((day, c)) for c in pool]
        covered = sum(v is not None for v in observed)
        total = market.get(day)
        shares.append(dict(entity_id=entity, tdi=day, amount_coverage=covered,
            members=len(pool), amt_share=sum(observed)/total if covered==len(pool) and total else None))
        previous = current
    return rows, positions, shares


def update():
    from AshareData.utils.exchanges_utils.a_open import get_trade_date_list
    from AshareData.datautils.dataloaders.feature_build.nontheme_registry import filtered_ids
    from AshareData.paths import DAILY_KLINE_TS_DIR
    import polars as pl
    dates = [str(d).replace('-', '') for d in get_trade_date_list()]
    date_index = {d:i for i,d in enumerate(dates)}
    members = pd.read_parquet('/home/leon/TradingMan/AshareData/dataset/built_data/misc/kpl_theme_members.parquet')
    members = members[(members.entity_id > 0) & ~members.entity_id.isin(filtered_ids())]
    last = int(members.trade_date_idx.max())
    first = max(0, last-750)
    events = pd.read_parquet(OUT/'stock_day_event.parquet')
    if int(events.tdi.max()) < last:
        raise RuntimeError('事件表未更新到成员数据日，拒绝将缺失日当作零事件')
    channels = {}
    for r in events[events.tdi.between(first,last)].sort_values('ch', ascending=False).itertuples():
        channels.setdefault(int(r.tdi), {})[str(r.code).zfill(6)] = (int(r.ch), int(r.n_boards) if pd.notna(r.n_boards) else 0)
    files = sorted(str(p) for p in Path(DAILY_KLINE_TS_DIR).glob('*.csv'))
    quotes = (pl.scan_csv(files, schema_overrides={'date':pl.String,'code':pl.String}, extra_columns='ignore')
        .select('date','code','amount').filter(pl.col('date').str.replace_all('-','').is_between(pl.lit(dates[first]),pl.lit(dates[last])))
        .collect().to_pandas())
    quotes['tdi'] = quotes.date.str.replace('-','').map(date_index)
    quotes['code'] = quotes.code.str[-6:]
    quotes = quotes.drop_duplicates(['tdi','code'])
    quotes['amount'] = pd.to_numeric(quotes.amount,errors='coerce')
    if quotes.amount.isna().any():
        raise RuntimeError('日线成交额有缺失，需先修复行情数据')
    amounts = dict(zip(zip(quotes.tdi,quotes.code),quotes.amount))
    market = quotes.groupby('tdi').amount.sum().to_dict()
    generation = OUT/'v2_daily'/uuid.uuid4().hex
    generation.mkdir(parents=True)
    states, shares = [], []
    for entity, frame in members.groupby('entity_id'):
        entering = {int(t):set(g.code.astype(str).str.zfill(6)) for t,g in frame.groupby('trade_date_idx')}
        s,p,a = build_pool(int(entity), entering, channels, amounts, market, first,last)
        if not s:
            continue
        states.extend(s); shares.extend(a)
        pd.DataFrame(p).to_parquet(generation/f'positions-{entity}.parquet',index=False)
    pd.DataFrame(states).to_parquet(generation/'state.parquet',index=False)
    pd.DataFrame(shares).to_parquet(generation/'amount.parquet',index=False)
    meta = dict(version='v2_daily', path=str(generation), last_tdi=last, first_tdi=first,
                tolerance=5, membership='all_attributions', window_truncated=True)
    temp = OUT/'v2_daily/current.tmp'
    temp.write_text(json.dumps(meta,ensure_ascii=False),encoding='utf-8')
    os.replace(temp,OUT/'v2_daily/current.json')
    print('v2_daily published',len(states),'rows',last,flush=True)

if __name__ == '__main__':
    update()
