import numpy as np
import pandas as pd

from AshareData.datautils.dataloaders.feature_build import (
    build_cache, snapshot_tail, c1430_features, vp15_rank,
)
from AshareData.datautils.kline_scripts.m15 import update_m15 as minute
from AshareData.utils.exchanges_utils import a_open


def test_intraday_plan_only_requests_today(tmp_path, monkeypatch):
    code = 'sh.600000'
    today = '2026-12-16'
    monkeypatch.setattr(minute, 'M15_DIR', str(tmp_path))
    updater = minute.M15Updater(c1430=True)
    updater.ts_dir = str(tmp_path/'daily')
    (tmp_path/'daily').mkdir()
    (tmp_path/'daily'/f'{code}.csv').write_text('date,volume\n2020-01-02,100\n')
    monkeypatch.setattr(updater, '_start_of', lambda _: '2020-01-02')
    monkeypatch.setattr(updater, '_target_date', lambda: today)
    monkeypatch.setattr(minute, '_coverage', lambda _: 1/0)
    args = code, [today], today
    assert updater._plan_m15(*args) == ((32, False), [])
    path = tmp_path/f'{code}.csv'
    def save(slots):
        path.write_text('date,time,code\n'+''.join(f'{today},{t},{code}\n' for t in slots))
    save(c1430_features.PM_SLOTS[:-1])
    assert updater._plan_m15(*args) == ((32, False), [])
    save(c1430_features.PM_SLOTS[1:-1])
    assert updater._plan_m15(*args) == ((32, True), [])
    save(c1430_features.PM_SLOTS[3:])
    assert updater._plan_m15(*args) == ((32, True), [])
    save(c1430_features.PM_SLOTS)
    assert updater._plan_m15(*args) is None


def test_append_crosses_page_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(snapshot_tail, 'PAGE_SIZE', 2)
    path = tmp_path/'part_00000.npy'
    page = np.array([[1.],[2.]], dtype='float32')
    np.save(path, page)
    page[-1] = 3.
    snapshot_tail.append_row(path, page, np.array([4.]))
    np.testing.assert_array_equal(np.load(path), [[1.],[3.]])
    np.testing.assert_array_equal(np.load(tmp_path/'part_00001.npy'), [[4.]])


def test_trust_requires_unchanged_history_and_exact_append(tmp_path, monkeypatch):
    code = 'sh.600000'
    monkeypatch.setitem(snapshot_tail.calc.KLINE_DIRS, 'm15', str(tmp_path))
    minute_path = tmp_path/(code+'.csv')
    daily = tmp_path/'daily.csv'
    daily.write_text('d')
    minute_path.write_text('history')
    roots = [tmp_path/'kline',tmp_path/'kline_1430']
    pages = []
    for root in roots:
        page = root/code/'part_00000.npy'
        page.parent.mkdir(parents=True)
        np.save(page,np.ones(1))
        pages.append(page)
    d = build_cache.stamp(daily)
    before = build_cache.stamp(minute_path)
    stock = [[d,before,d],build_cache.snapshot(pages),'20261215']
    minute_path.write_text('history plus today')
    receipt = [before,build_cache.stamp(minute_path)]
    assert snapshot_tail.trusted_history(code, stock, receipt, roots, daily)
    assert not snapshot_tail.trusted_history(code, stock, None, roots, daily)
    pages[1].unlink()
    assert not snapshot_tail.trusted_history(code, stock, receipt, roots, daily)


def test_rank_cache_gap_and_pivot_change(tmp_path, monkeypatch):
    dates = a_open.trade_date_list[-120:]
    root = tmp_path/'daily'
    root.mkdir()
    monkeypatch.setattr(vp15_rank,'KL_DIR',str(root))
    monkeypatch.setattr(vp15_rank,'BUILT_DATA_DIR',str(tmp_path))
    monkeypatch.setattr(vp15_rank,'OUT_PQ',str(tmp_path/'close.parquet'))
    monkeypatch.setattr(vp15_rank,'OUT_PQ_1430',str(tmp_path/'snapshot.parquet'))
    monkeypatch.setattr(vp15_rank,'save_key_table',lambda *a, **kw:0)
    def write(append):
        for code in ('sh.600000','sz.000001'):
            history = dates[:-1] if code.startswith('sh') else dates[:-40]+dates[-4:-1]
            data = pd.DataFrame(dict(code=code,date=history,turn=1.,pctChg=1.,isST=0))
            if append:
                data.loc[len(data)] = [code,dates[-1],2.,-5.,0]
            data.to_csv(root/(code+'.csv'),index=False)
    t = a_open.get_trade_date_idx(dates[-1])
    extra = pd.DataFrame(dict(code=['600000','000001'],t=t,date=dates[-1],turn=2.,pctChg=-5.,isST=0))
    monkeypatch.setattr(vp15_rank,'_intraday_panel',lambda _:extra)
    write(False)
    vp15_rank.build()
    live = vp15_rank.build(intraday=True)
    write(True)
    full = vp15_rank.build()
    pd.testing.assert_frame_equal(live,full,check_exact=True)


def test_fast_append_matches_repair_with_rounding_and_limit(tmp_path, monkeypatch):
    import json
    from AshareData.datautils.dataloaders.feature_build import (
        feature_calc as calc, model_ready as store, update_c1430 as u,
    )
    from AshareData.utils.exchanges_utils import stock_utils
    from AshareData.utils.kline_data_utils import kline_ts_reader as reader
    from AshareData.utils.exchanges_utils.a_open import get_trade_date_list
    code = 'sh.600000'
    roots = (tmp_path/'kline',tmp_path/'kline_1430')
    monkeypatch.setattr(stock_utils, '_limit_table', lambda: {})
    monkeypatch.setattr(u,'KLINE_DIR',str(roots[0]))
    monkeypatch.setattr(u,'KLINE1430_DIR',str(roots[1]))
    monkeypatch.setattr(store,'KLINE_NPY_DIR',str(roots[0]))
    monkeypatch.setattr(u,'DAILY_KLINE_TS_DIR',str(tmp_path))
    monkeypatch.setattr(reader,'TS_DIR',str(tmp_path))
    monkeypatch.setattr(calc,'_daily_reader',lambda: reader.read_daily)
    monkeypatch.setitem(calc.KLINE_DIRS,'m15',str(tmp_path/'m15'))
    (tmp_path/'m15').mkdir()
    dates = get_trade_date_list()[-258:-1]
    today = dates[-1]
    raw = pd.DataFrame(dict(date=pd.to_datetime(dates[:-1]).strftime('%Y-%m-%d'),
        code=code,open=81.01,high=83.,low=79.,close=81.01,preclose=81.01,
        volume=100.,amount=8101.01,turn=2.,tradestatus=1.,pctChg=0.,isST=0))
    dp = tmp_path/f'{code}.csv'
    raw.to_csv(dp,index=False)
    mp = tmp_path/'m15'/dp.name
    bars = raw[['date','code','open','high','low','close','volume','amount']].copy()
    bars['time'] = [list(c1430_features.SLOT_MIN)]*len(bars)
    bars = bars.explode('time').reset_index(drop=True)
    bars['close'] = 81.+np.sin(np.arange(len(bars)))
    bars.to_csv(mp,index=False)
    full, _ = calc.build_merged_feature(code,True)
    cols = sorted(set(full.columns)-{'date','code'})
    for root in roots:
        root.mkdir()
        (root/'columns.json').write_text(json.dumps({'cols':cols}))
    before = build_cache.stamp(mp)
    incoming = bars.tail(16).iloc[:14].copy()
    incoming['date'] = pd.to_datetime(today).strftime('%Y-%m-%d')
    incoming['close'] = 89.11
    incoming['high'] = 89.11
    incoming.to_csv(mp,mode='a',index=False,header=False)
    def run(fast):
        for root in roots:
            u.write_code_pages(str(root),code,full,rebuild=True)
        stamp = build_cache.stamp(dp)
        stock = [[stamp,before,stamp],build_cache.snapshot(
            p for root in roots for p in (root/code).glob('part_*.npy')),dates[-2]]
        fresh = {}
        ud, t0 = u.c1430_today_code(code,today,(None,None),stock,
                                    [before,build_cache.stamp(mp)] if fast else None,fresh)
        assert bool(fresh) == fast
        return ud,t0,[np.load(p) for root in roots for p in sorted((root/code).glob('part_*.npy'))]
    ud1,t1,p1 = run(True)
    ud2,t2,p2 = run(False)
    assert t1==t2 and ud1==ud2 and ud1
    assert len(p1)==len(p2)==4
    for left,right in zip(p1,p2):
        np.testing.assert_array_equal(left,right)
