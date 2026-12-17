"""Fast append for a single intraday session. Never write the original history."""
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd

from AshareData.utils.read_file_utils import read_last_lines
from AshareData.utils.exchanges_utils.a_open import get_trade_date_idx
from . import feature_calc as calc
from .model_ready import PAGE_SIZE
from .c1430_features import SLOT_FEATS, SLOT_MIN


def minute_tail(code, today):
    """Read enough complete prior bars for the existing 100-bar seed window."""
    path = Path(calc.KLINE_DIRS['m15'], code + '.csv')
    if not path.exists():
        return None
    with path.open() as f:
        header = f.readline()
    lines = read_last_lines(path, n_lines=192)
    if len(lines) < 192 or lines[0].startswith('date'):
        return None
    frame = pd.read_csv(io.StringIO(header + '\n'.join(lines)))
    if not frame.time.isin(SLOT_MIN).all():
        return None
    frame['date'] = frame.date.str.replace('-', '')
    if not frame.date.is_monotonic_increasing or frame.date.iloc[-1] > today:
        return None
    frame = frame.drop_duplicates(['date','time'], keep='last')
    if not frame.groupby('date').time.diff().dropna().gt(0).all():
        return None
    return frame


def append_row(path, page, row):
    if len(page) == PAGE_SIZE:
        # A revised final row must be published before sealing a full page.
        if not np.array_equal(page, np.load(path), equal_nan=True):
            tmp = path.with_suffix(f'.{os.getpid()}.tmp.npy')
            np.save(tmp, page)
            os.replace(tmp, path)
        n = int(path.stem.split('_')[1])
        path = path.with_name(f'part_{n+1:05d}.npy')
        page = page[:0]
    tmp = path.with_suffix(f'.{os.getpid()}.tmp.npy')
    np.save(tmp, np.vstack((page, row.astype(np.float32))))
    os.replace(tmp, path)


def try_append(code, today, raw, qfq, minutes, lim_up, roots, columns, frame_fn, fresh=None):
    """Return None on gaps, corrections, incomplete anchors, or post-close inputs."""
    previous = get_trade_date_idx(today) - 1
    if previous < 0 or len(qfq) < 102 or len(qfq) != len(raw) or len(minutes) < 116:
        return None
    if get_trade_date_idx(qfq.date.iloc[-2]) != previous:
        return None
    history = minutes[minutes.date < today]
    if len(history) < 100 or history.date.iloc[-1] != qfq.date.iloc[-2]:
        return None
    # A suspended session may require synthetic minutes. Use the repair path.
    if not (qfq.volume.iloc[-10:-1] > 0).all():
        return None
    pages = []
    for root in roots:
        paths = sorted(Path(root,code).glob('part_*.npy'))
        if not paths or len(paths) != (len(qfq)-2)//PAGE_SIZE+1:
            return None
        page = np.load(paths[-1], allow_pickle=False)
        if not len(page) or len(page) != (len(qfq)-2)%PAGE_SIZE+1:
            return None
        pages.append((paths[-1],page))
    tail = pages[0][1][-1]
    if tail[columns.index('trade_date_idx')] != previous:
        return None
    if not all(np.isfinite(tail[i]) for i,c in enumerate(columns) if c.startswith('m15_')):
        return None
    # Use the same lookback and numerical operations as build_merged_feature.
    check = ['open','high','low','close','volume','amount']
    values = qfq.iloc[-2][check].to_numpy(float)
    stored = tail[[columns.index(c) for c in check]].astype(float)
    # Match the reference tail revision test even for float32 rounding.
    dirty = not np.allclose(stored, values, rtol=0, atol=1e-6, equal_nan=True)
    n = 2 if dirty else 1
    last = qfq.date.iloc[-1-n]
    if (minutes.date <= last).sum() < 100:
        return None
    daily = calc.build_daily_kline_feature(code, qfq.iloc[-100-n:], latest_date=last)
    bars = calc.build_m15_kline_feature(code, minutes, latest_date=last)
    records = {item['date']: item for item in daily.to_dict('records')}
    for bar in bars.itertuples():
        if bar.date not in records:
            return None
        for field in SLOT_FEATS:
            records[bar.date][f'm15_{int(bar.time):04d}_{field}'] = getattr(bar,field)
    if dirty:
        revised = records[qfq.date.iloc[-2]]
        tail[:] = [revised.get(c, np.nan) for c in columns]
    row = records[today]
    # The 14:30 kernel uses historical real OHLC and float-share inputs.
    # Only the final pseudo bar contributes to the final row.
    daily_tail = qfq.tail(300).copy()
    daily_tail['trade_date_idx'] = [get_trade_date_idx(d) for d in daily_tail.date]
    daily_tail['code_idx'] = row['code_idx']
    for col in calc.PARQUET_NUM_SCHEMA:
        if col not in daily_tail:
            daily_tail[col] = np.nan
    from .c1430_features import TECH15
    for col in TECH15:
        daily_tail[col] = np.nan
    overlay, ud, valid, _ = frame_fn(code, daily_tail, raw.tail(300), qfq.tail(300),
                                     minutes[minutes.date >= qfq.date.iloc[-2]], lim_up)
    if not valid[-1]:
        return None
    snapshot = row.copy()
    snapshot.update(overlay.iloc[-1][['high','low','close','volume','amount',
                                     'pctChg','turn',*TECH15]].to_dict())
    for slot in (1445,1500):
        for field in SLOT_FEATS:
            snapshot[f'm15_{slot}_{field}'] = 0.
    if fresh is not None:
        fields = ['trade_date_idx', 'code_idx', 'pctChg', 'amount']
        ix = [columns.index(c) for c in fields]
        fresh[code] = np.array([pages[1][1][-1, ix], [snapshot[k] for k in fields]], dtype=np.float32)
    for (path,page), record in zip(pages, (row,snapshot)):
        append_row(path, page, np.array([record.get(c,np.nan) for c in columns]))
    return ud.to_dict('records'), previous


def trusted_history(code, stock, receipt, roots, daily_path):
    from .build_cache import stamp, snapshot
    if not stock or stock[0][0] != stamp(daily_path) or stock[0][2] != stock[0][0]:
        return False
    current = stamp(Path(calc.KLINE_DIRS['m15'], code+'.csv'))
    if not current or receipt != [stock[0][1], current]:
        return False
    return stock[1] == snapshot(p for root in roots for p in Path(root,code).glob('part_*.npy'))
