import numpy as np
import pandas as pd

from AshareData.datautils import update_all
from AshareData.datautils.dataloaders.feature_build import (
    build_cache, c1430_features as cap, feature_utils as tech, update_c1430 as overlay,
)
from AshareData.datautils.kline_scripts.m15 import update_m15 as minute


def test_provider_dependencies():
    steps, _ = update_all.plan_steps()
    done = []
    def run(i, step):
        key = step[0]
        if key == 'm15':
            assert 'v2' in done
        if key == 'sina_text':
            assert 'cninfo' in done
        if key == 'fundamentals':
            assert {'v2', 'cninfo'} <= set(done)
        if key == 'daily_events':
            assert {'cls', 'em724', 'sina_text'} <= set(done)
        if key == 'feature':
            assert len(done) == len(steps)-1
        done.append(key)
    update_all.execute_steps(steps, run)
    assert sorted(done) == sorted(s[0] for s in steps)


def test_cache_checks_outputs_and_input(tmp_path, monkeypatch):
    monkeypatch.setattr(build_cache, 'BUILT_DATA_DIR', tmp_path)
    target = tmp_path/'test.npy'
    calls = []
    def write():
        calls.append(1)
        target.write_bytes(b'abc')
    for v in (1, 1, 2):
        build_cache.cached('test', v, lambda: [target], write)
    assert len(calls) == 2
    target.unlink()
    build_cache.cached('test', 2, lambda: [target], write)
    assert len(calls) == 3


def test_coverage_skips_partial_and_invalidates_revisions(tmp_path, monkeypatch):
    monkeypatch.setattr(minute, 'M15_DIR', str(tmp_path))
    daily = tmp_path/'daily'
    daily.mkdir()
    code = 'sh.600000'
    (daily/f'{code}.csv').write_text('date,volume\n2026-12-15,1\n')
    bars = tmp_path/f'{code}.csv'
    bars.write_text('date,time\n'+'2026-12-15,1000\n'*16)
    updater = minute.M15Updater()
    updater.ts_dir = str(daily)
    monkeypatch.setattr(updater, '_start_of', lambda _: '2026-12-15')
    monkeypatch.setattr(updater, '_target_date', lambda: '2026-12-15')
    args = code, ['2026-12-15'], '2026-12-15'
    assert updater._plan_m15(*args) is None
    assert code in updater.complete
    bars.write_text('date,time\n'+'2026-12-15,1000\n'*15)
    assert updater._plan_m15(*args) is not None


def test_revised_sparse_rows_can_disappear(tmp_path, monkeypatch):
    monkeypatch.setattr(overlay, 'ROOT', str(tmp_path))
    cols = ['trade_date_idx','code_idx','is_limit_up']
    df = pd.DataFrame([[1, 1, 1], [1, 2, -1]], columns=cols)
    overlay.write_key_rows('up', df, cols)
    overlay.write_key_rows('up', pd.DataFrame(), cols, replace_codes=[1])
    np.testing.assert_array_equal(np.load(tmp_path/'up/keys.npy'), [100002])


def test_kdj_against_scalar_full_history():
    x = np.random.default_rng(4).normal(size=1000).cumsum()
    x[50:61] = 12.
    k, d, j = tech.calculate_kdj(*([x[:,None]]*3))
    a = b = 50.
    for i in range(9, len(x)):
        lo, hi = min(x[i-8:i+1]), max(x[i-8:i+1])
        rsv = (x[i]-lo)/(hi-lo)*100 if hi != lo else 50.
        a = 2/3*a + 1/3*rsv
        b = 2/3*b + 1/3*a
        assert (k[i,0],d[i,0],j[i,0]) == (a,b,3*a-2*b)


def test_vector_bar_matches_partial_and_shuffled_days():
    times = [945,1000,1015,1030,1045,1100,1115,1130,1315,1330,1345,1400,1415,1430,1445,1500]
    dates = [f'202612{i:02d}' for i in range(1, 5)]
    raw = pd.DataFrame(dict(date=dates, high=11., low=8., close=10., preclose=10.,
                            volume=100., amount=1000., turn=2., pctChg=0.,
                            code_idx=1, trade_date_idx=range(4)))
    bars = pd.DataFrame([(day,t) for day,slots in zip(dates, [times,times[2:],times[3:],times[:-3]])
                         for t in slots], columns=['date','time'])
    bars = bars.assign(open=10.,high=11.,low=9.,close=11.,volume=1.,amount=np.arange(len(bars))*.3)
    result, ud, valid, st = cap.build_c1430_frame(
        raw, raw, raw, bars.sample(frac=1,random_state=2), {d:(11.,9.,False) for d in dates}, None)
    assert list(valid) == [True,True,False,False]
    assert len(ud) == 2
    for i,day in enumerate(dates[:2]):
        group = bars[bars.date == day]
        assert result.amount.iloc[i] == cap.pseudo_bar(group)[-1]
        assert ud.first_limit_min.iloc[i] == cap.limit_path(group,(11.,9.,False))[0]


def test_market_increment_matches_rebuild_after_corrections(tmp_path, monkeypatch):
    import json
    from AshareData.datautils.dataloaders.feature_build import (
        build_all_feature as build, model_ready as store, feature_calc as calc,
    )
    from AshareData.utils.exchanges_utils import stock_utils, a_open
    from AshareData.utils.kline_data_utils import kline_ts_reader
    codes = ['sh.600000', 'sz.000001']
    roots = {name: tmp_path/name for name in ('daily', 'm15', 'kline', 'kline_1430')}
    for p in roots.values():
        p.mkdir()
    monkeypatch.setattr(build, 'FeatDIR', str(tmp_path))
    monkeypatch.setattr(build, 'get_code_list', lambda: codes)
    monkeypatch.setattr(build, 'lim_up_for', lambda c: (None, None))
    monkeypatch.setattr(stock_utils, '_limit_table', lambda: {})
    monkeypatch.setattr(overlay, 'ROOT', str(tmp_path))
    monkeypatch.setattr(overlay, 'KLINE_DIR', str(roots['kline']))
    monkeypatch.setattr(overlay, 'KLINE1430_DIR', str(roots['kline_1430']))
    monkeypatch.setattr(overlay, 'DAILY_KLINE_TS_DIR', str(roots['daily']))
    monkeypatch.setattr(store, 'KLINE_NPY_DIR', str(roots['kline']))
    monkeypatch.setattr(kline_ts_reader, 'TS_DIR', str(roots['daily']))
    monkeypatch.setattr(build, '_daily_reader', lambda: kline_ts_reader.read_daily)
    monkeypatch.setattr(calc, '_daily_reader', lambda: kline_ts_reader.read_daily)
    for name in ('daily','m15'):
        monkeypatch.setitem(calc.KLINE_DIRS, name, str(roots[name]))
    for mod in (build, overlay):
        monkeypatch.setattr(mod, 'PAGE_SIZE', 60)
    dates = sorted(d for d in a_open.get_trade_date_list() if d >= '20200101')[:121]
    times = [945,1000,1015,1030,1045,1100,1115,1130,1315,1330,1345,1400,1415,1430,1445,1500]
    def save(code,n):
        d = pd.DataFrame(dict(date=pd.to_datetime(dates[:n]).strftime('%Y-%m-%d'),
            open=10.,code=code,high=11.,low=9.,close=10.,preclose=10.,volume=160.,
            amount=1600.,turn=1.,tradestatus=1,pctChg=0.,isST=0))
        d.to_csv(roots['daily']/(code+'.csv'),index=False)
        bars = d[['date','code','open','high','low','close','volume','amount']].copy()
        bars['time'] = [times]*n
        bars = bars.explode('time').reset_index(drop=True)
        if n > 120:
            bars.loc[32,'close'] = 9.5
        bars.to_csv(roots['m15']/(code+'.csv'),index=False)
    for code in codes:
        save(code,120)
    df, _ = calc.build_merged_feature(codes[0], True)
    cols = sorted(set(df.columns)-{'date','code'})
    (roots['kline_1430']/'columns.json').write_text(json.dumps({'cols':cols}))
    def run(full):
        build.build_base_feature(workers=2, rebuild=full)
        return {p:np.load(p) for p in tmp_path.rglob('*.npy')}
    run(True)
    save(codes[0],121)
    inc = run(False)
    (roots['kline']/codes[1]/'part_00000.npy').unlink()
    for other in [run(False),run(False),run(True)]:
        assert inc.keys()==other.keys()
        for key in inc:
            np.testing.assert_array_equal(inc[key],other[key])
