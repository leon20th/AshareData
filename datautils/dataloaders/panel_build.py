"""Build a dated stock panel with caller-owned feature and eligibility transforms.

Data access, calendar alignment, sharding and storage live in AshareData. The
caller supplies model feature semantics; this module imports no model project.
"""
from pathlib import Path
import resource

import numpy as np

from AshareData.dataloader import KlineDataConfig, _KlineDataStorage


def build_panel(directory, codes, first, settlement, transform, eligibility, width=72, history=60):
    if history < 60:
        raise ValueError('Eligibility history must cover the 60-day model input')
    directory = Path(directory)
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError(directory)
    directory.mkdir(parents=True, exist_ok=True)
    soft = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    block = min(64, max(1, (soft-64)//20)) if soft > 0 else 64
    ids = np.full(len(codes), -1, np.int64)
    for a in range(0, len(codes), block):
        group = codes[a:a+block]
        first_text, end_text = (f'{v//10000:04d}-{v//100%100:02d}-{v%100:02d}'
                                for v in (first, settlement))
        store = _KlineDataStorage(config=KlineDataConfig(
            feature_len=max(62, history), special_codes=list(group), begin_date=first_text, end_date=end_text))
        calendar = np.asarray(store.trade_dates).astype(int)
        if a == 0:
            lo, stop = calendar.searchsorted([first, settlement])
            if lo < history or stop <= lo or calendar[lo] != first or calendar[stop] != settlement:
                raise ValueError('Panel endpoints must be available trading dates')
            days, n = int(stop-lo), len(codes)
            price = np.zeros((n, days), np.float32)
            market = np.zeros((n, days, 4), np.float32)
            inputs = np.lib.format.open_memmap(directory/'peer_inputs.partial.npy', mode='w+',
                                               dtype=np.float32, shape=(n, days+59, width))
            inputs[:] = 0
        for i, code in enumerate(group, a):
            source = store.code_arrays[code]
            names = list(store.code_columns)
            ticks = source[:, names.index('trade_date_idx')]
            left, right = np.searchsorted(ticks, [lo-history, stop+1])
            ids[i] = int(source[0, names.index('code_idx')])
            if left == right:
                continue
            raw = dict(zip(names, np.asarray(source[left:right]).T))
            dates = raw['trade_date_idx'].astype(np.int64)
            if not np.all(raw['code_idx'] == ids[i]) or (np.diff(dates) <= 0).any():
                raise ValueError(f'Invalid source index for {code}')
            for values, fields in (store.lookup_updown(dates, int(ids[i])), store.lookup_market(dates)):
                raw.update(zip(fields, values.T))
            state = np.asarray(eligibility(dates, raw), dtype=np.float32)
            features = np.asarray(transform(raw), dtype=np.float32)
            if features.shape != (len(dates), width) or state.shape != (len(dates), 4):
                raise ValueError('Wrong transform dimensions')
            if not np.isfinite(features).all() or not np.isfinite(state).all():
                raise ValueError(f'Nonfinite transform for {code}')
            visible = (dates >= lo) & (dates < stop)
            market[i, dates[visible]-lo] = state[visible]
            price[i, dates[visible]-lo] = raw['close'][visible]
            use = (dates >= lo-59) & (dates < stop)
            inputs[i, dates[use]-lo+59] = features[use]
        del store
        print('panel stocks', min(a+block, len(codes)), flush=True)
    if len(np.unique(ids)) != len(ids) or (ids < 0).any():
        raise ValueError('Invalid panel stock ids')
    inputs.flush()
    (directory/'peer_inputs.partial.npy').replace(directory/'peer_inputs.npy')
    np.savez(directory/'panel.partial.npz', market=market, price=price, dates=calendar[lo:stop+1],
             codes=np.asarray(codes), stock_ids=ids, tdi=np.arange(lo, stop))
    (directory/'panel.partial.npz').replace(directory/'panel.npz')
