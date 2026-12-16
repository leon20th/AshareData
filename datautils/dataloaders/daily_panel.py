"""Point-in-time stock-day batches for a 60-session daily feature panel.

The caller owns its feature transform. Future rows are read only for supervision.
No dataset split, output directory, checkpoint or trading policy is configured here.
"""
from pathlib import Path
import resource
import numpy as np
import torch

LOOKBACK = 60
HORIZON = 20


def split_days(dates, last_settlement, first_validation):
    dates = np.asarray(dates)
    if (len(dates) <= HORIZON or np.any(np.diff(dates) <= 0)
            or last_settlement >= first_validation):
        raise ValueError("Invalid calendar or overlapping split")
    train = np.flatnonzero(dates[HORIZON:] <= last_settlement)
    valid = np.flatnonzero(dates[:-HORIZON] >= first_validation)
    if not len(train) or not len(valid):
        raise ValueError("Need complete paths on both sides")
    return train, valid


def event_labels(ohlc, limit, flag):
    centered = 2 * ohlc[..., 3] - 1
    up = flag > 0
    down = (flag < 0) | (ohlc[..., 3] <= 1.e-4 / (2 * limit))
    return np.stack((up, down, centered >= .7, centered <= -.7,
                     ~up & ~down & (np.abs(centered) <= .2)), -1).astype(np.float32)


def targets(raw, flag):
    """Input [stock, 59 warmup + decisions + settlement, 9 raw columns].
    Return [stock, complete horizons, 17 targets]. Missing paths are masked separately.
    """
    windows = np.lib.stride_tricks.sliding_window_view
    op, hi, lo, close, previous, volume, turn, pct, limit = np.moveaxis(raw, -1, 0)
    limit = np.maximum(limit, 1e-4)
    base = np.maximum(previous.astype(float), 1.e-4)
    change = np.stack([(v-base)/base for v in (op,hi,lo)] + [pct.astype(float)/100], -1)
    ohlc = np.clip((change+limit[...,None])/(2*limit[...,None]),0.,1.).astype(np.float32)
    events = event_labels(ohlc, limit, flag)
    ok = np.isfinite(raw).all(-1) & (close>0) & (previous>0) & (volume>0)
    tail = slice(LOOKBACK, 1-HORIZON)
    usable = windows(ok[:,LOOKBACK:],HORIZON,axis=1).all(-1)
    vmax = windows(volume[:,:-HORIZON], LOOKBACK, axis=1).max(-1).clip(1.e-6)
    ratio = (volume[:,tail]/vmax).clip(0,20)
    prices = windows(pct[:,LOOKBACK:], HORIZON, axis=1)
    levels = np.cumprod(1 + prices.astype(float)/100, axis=-1)
    peak = np.maximum(1, np.maximum.accumulate(levels, axis=-1))
    scale = windows(limit[:,LOOKBACK:],HORIZON,axis=1).mean(-1,dtype=float)
    top = (peak[...,-1]-1)/scale
    draw = (1-levels/peak).max(-1)/scale
    rates = windows(events[:,LOOKBACK+1:,:4], HORIZON-1, axis=1).mean(-1)
    y = np.concatenate((events[:,tail],ohlc[:,tail],ratio[...,None],
                        turn[:,tail,None]/100,top[...,None],draw[...,None],rates),-1)
    usable &= np.isfinite(y).all(-1)
    y[~usable] = 0
    return y.astype(np.float32), usable


def label_shards(panel, block=128):
    """Read only the raw columns required for labels, checking the input grid."""
    from AshareData.dataloader import KlineDataConfig, _KlineDataStorage
    keys = ('open','high','low','close','preclose','volume','turn','pctChg','price_limit')
    codes, tdi, ids = panel['codes'],panel['tdi'],panel['stock_ids']
    prices = panel['price']
    low, high = int(tdi[0])-LOOKBACK+1, int(tdi[-1])+1
    if not np.array_equal(tdi,np.arange(low+LOOKBACK-1, high)):
        raise ValueError('Non-contiguous calendar')
    limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if limit > 0:
        block = min(block,max(1,(limit-64)//20))
    for a in range(0,len(codes),block):
        group = codes[a:a+block].tolist()
        store = _KlineDataStorage(config=KlineDataConfig(feature_len=62,special_codes=group))
        if not np.array_equal(np.asarray(store.trade_dates)[tdi[0]:high+1].astype(int),panel['dates']):
            raise ValueError('Source calendar differs from panel')
        cols = list(store.code_columns)
        take = [cols.index(k) for k in keys]
        raw = np.zeros((len(group), high-low+1,len(keys)),np.float32)
        flags = np.zeros(raw.shape[:2],np.float32)
        for j,code in enumerate(group):
            source = store.code_arrays[code]
            ticks = source[:,cols.index('trade_date_idx')]
            l,r = np.searchsorted(ticks,[low,high+1])
            idx = ticks[l:r].astype(int)
            if not len(idx):
                continue
            if not np.all(source[l:r,cols.index('code_idx')] == ids[a+j]) or (np.diff(idx)<=0).any():
                raise ValueError(f'Misaligned stock {code}')
            raw[j,idx-low] = np.asarray(source[l:r])[:,take]
            flags[j,idx-low] = store.lookup_updown(idx,int(ids[a+j]))[0][:,0]
        del store
        if not np.array_equal(raw[:,LOOKBACK-1:-1,3],prices[a:a+len(group)],equal_nan=True):
            raise ValueError('Source prices changed. Refresh daily inputs first.')
        yield a, *targets(raw,flags)


def chunks(live, days, batch, seed):
    """Shuffle *within* date, then shuffle the resulting same-day batches.
    Pad evenly sized groups with -1. Never use label availability to pick peers.
    """
    if batch < 2:
        raise ValueError('Batch must be >=2')
    rng = np.random.default_rng(seed)
    result = []
    for day in days:
        valid = rng.permutation(np.flatnonzero(live[day]))
        if not len(valid):
            continue
        count = (len(valid)+batch-1)//batch
        width = (len(valid)+count-1)//count
        rows = np.full((count,batch+1),-1,np.int32)
        rows[:,0] = day
        # Interleave stock indices to avoid tiny final groups.
        rows[:,1:width+1] = np.pad(valid,(0,width*count-len(valid)),
                                    constant_values=-1).reshape(width,count).T
        result.append(rows)
    if not result:
        raise ValueError('No eligible stock-days')
    batches = np.concatenate(result)
    rng.shuffle(batches)
    return batches


def news_index(keys, first, count, ids, slots=4, lag=1):
    """Recent news over 60 indexed sessions, ending at decision-lag.

    Packed age codes are 1..60 (most recent eligible date is 1); zero means
    missing. For lag0 this is elapsed sessions + 1, for lag1 elapsed sessions.
    Lag0 follows the announcement index convention, not close-time availability.
    """
    if lag not in (0, 1):
        raise ValueError('Announcement lag must be 0 or 1')
    first = int(first) + 1 - lag
    if (not len(keys) or (np.diff(keys)<=0).any() or slots<1 or
            len(np.unique(ids))!=len(ids) or min(ids)<0 or max(ids)>=100000):
        raise ValueError('Invalid news or panel keys')
    start = int(first)-LOOKBACK
    lo, hi = keys.searchsorted([start*100000,(int(first)+count-1)*100000])
    dates,codes = divmod(keys[lo:hi],100000)
    reverse = np.full(100000,-1,int)
    reverse[ids] = np.arange(len(ids))
    keep = reverse[codes]>=0
    grid = np.zeros((LOOKBACK+count-1,len(ids)),np.int32)
    grid[dates[keep]-start,reverse[codes[keep]]] = 1+np.flatnonzero(keep)
    last = np.zeros((len(ids),slots),np.int32)
    stamp = np.full_like(last,-LOOKBACK)
    packed = np.zeros((count,len(ids),slots),np.int32)
    if hi-lo >= (1<<25):
        raise ValueError('Announcement index exceeds packing range')
    for t,row in enumerate(grid):
        changed = np.flatnonzero(row)
        last[changed,1:] = last[changed,:-1]
        stamp[changed,1:] = stamp[changed,:-1]
        last[changed,0] = row[changed]
        stamp[changed,0] = t
        if t+1>=LOOKBACK:
            age = t+1-stamp
            packed[t+1-LOOKBACK] = np.where(age<=LOOKBACK,last*64+age,0)
    return packed, slice(lo,hi)


class DailyPanel:
    """Compact resident daily features. Keep high dynamic range fields in fp32."""
    def __init__(self, directory, ann_dir, device, peaks, *, stock_ids=None, slots=4, lag=1,
                 dense_news=False):
        directory, ann_dir = Path(directory), Path(ann_dir)
        p = np.load(directory/'panel.npz')
        self.dates,self.codes = p['dates'],p['codes']
        self.live = (p['market'][...,0].T>0).copy()
        days,n = self.live.shape
        ids = p['stock_ids'] if stock_ids is None else stock_ids
        ticks = p['tdi']
        if (len(ids)!=n or len(ticks)!=days or len(self.dates)!=days+1 or
                not np.all(np.diff(ticks)==1)):
            raise ValueError('Wrong panel metadata')
        raw = np.load(directory/'peer_inputs.npy',mmap_mode='c')
        if raw.shape!=(n,days+LOOKBACK-1,72):
            raise ValueError('Wrong daily input size')
        self.device = torch.device(device)
        self.columns = list(peaks)
        self.steps = torch.arange(LOOKBACK,device=device)
        self.x = torch.empty(raw.shape,device=device,dtype=torch.float16)
        self.high = torch.empty((*raw.shape[:-1],len(peaks)),device=device)
        for i in range(0,n,128):
            buf = torch.from_numpy(raw[i:i+128]).to(device)
            self.high[i:i+128].copy_(buf[...,self.columns])
            buf[...,self.columns] = 0
            self.x[i:i+128].copy_(buf)
        keys = np.load(ann_dir/'ann_index.npy')
        news = np.load(ann_dir/'ann_emb_raw.f16.npy',mmap_mode='c')
        if news.shape!=(len(keys),768):
            raise ValueError('Misaligned announcement vectors')
        packed, span = news_index(keys,ticks[0],days,ids,slots,lag)
        self.articles = torch.from_numpy(packed).to(device)
        self.table = torch.zeros((span.stop-span.start+1,768),device=device,dtype=torch.float16)
        self.table[1:].copy_(torch.from_numpy(news[span]))
        self.news_grid = None
        if dense_news:
            news_days, news_codes = divmod(keys[span], 100000)
            reverse = np.full(100000, -1, np.int64)
            reverse[ids] = np.arange(n)
            selected = reverse[news_codes] >= 0
            grid = np.zeros((days+LOOKBACK-1, n), np.int32)
            first_news = int(ticks[0])-lag-LOOKBACK+1
            grid[news_days[selected]-first_news, reverse[news_codes[selected]]] = 1+np.flatnonzero(selected)
            self.news_grid = torch.from_numpy(grid).to(device)
        for array in (self.x,self.high,self.table):
            for block in array.flatten().split(8_000_000):
                if not block.isfinite().all():
                    raise ValueError('Nonfinite input or fp16 overflow')

    def gather(self, day, stocks):
        """Gather one decision date; labels never determine the context universe."""
        day = torch.as_tensor(day, device=self.device, dtype=torch.long)
        if day.ndim:
            raise ValueError('One market date per batch is required')
        stocks = torch.as_tensor(stocks, device=self.device, dtype=torch.long)
        idx = day + self.steps
        stock = stocks.long().clamp_min(0)
        x = self.x[stock[:,None],idx].float()
        x[...,self.columns] = self.high[stock[:,None],idx]
        info = self.articles[day.reshape(1),stock]
        return x,self.table[(info>>6).long()],info%64

    def members(self, day):
        if not 0 <= day < len(self.live):
            raise IndexError(day)
        return torch.as_tensor(np.flatnonzero(self.live[day]), device=self.device)

    def full_news(self, day, stocks):
        """Raw chronological 60-cell news window, retaining empty daily cells."""
        if self.news_grid is None:
            raise ValueError('Construct DailyPanel with dense_news=True')
        day = torch.as_tensor(day, device=self.device, dtype=torch.long)
        if day.ndim:
            raise ValueError('One market date per batch is required')
        stocks = torch.as_tensor(stocks, device=self.device, dtype=torch.long)
        ids = self.news_grid[day+self.steps, stocks[:, None]]
        return self.table[ids.long()]

