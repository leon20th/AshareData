import numpy as np
import pandas as pd
import pytest

from AshareData.datautils.dataloaders.feature_build.c1430_features import pseudo_bar
from AshareData.datautils.dataloaders.feature_build import update_c1430 as u


@pytest.mark.parametrize('tail', [1400, 1415, 1430])
def test_snapshot_requires_the_actual_1430_bar(tail):
    times = [945, 1000, 1015, 1030, 1045, 1100, 1115, 1130,
             1315, 1330, 1345, 1400, 1415, 1430, 1445, 1500]
    times = [t for t in times if t <= tail]
    frame = pd.DataFrame({'time': times, 'open': 10., 'close': 11.,
                          'high': 12., 'low': 9., 'volume': 100., 'amount': 1000.})
    result = pseudo_bar(frame)
    assert (result is not None) == (tail == 1430)
    if result:
        assert result == (10., 12., 9., 11., 1400., 14000.)


def test_postclose_repair_does_not_duplicate_or_overwrite_completed_today(monkeypatch):
    code, today = 'sh.600000', '20261215'
    daily = pd.DataFrame({'date': ['20261214'] * 60 + [today],
                          'close': [10.] * 60 + [11.], 'code': code,
                          'trade_date_idx': np.arange(61)})
    raw = daily.copy()
    raw['date'] = raw['date'].map(lambda d: f'{d[:4]}-{d[4:6]}-{d[6:]}')
    minute = pd.DataFrame({'date': [today], 'time': [1430]})
    read = lambda kind, code, *args, **kw: daily.copy() if kind == 'daily' else minute.copy()
    monkeypatch.setattr(u.pd, 'read_csv', lambda *a, **kw: raw.copy())
    monkeypatch.setattr(u, '_stored_tail_tdi', lambda *a: 59)
    monkeypatch.setattr(u, 'read_kline', read)
    monkeypatch.setattr(u.feature_calc, 'read_kline', read)
    monkeypatch.setattr(u, 'pseudo_bar', lambda day: (10., 11., 9., 10.5, 100., 1000.))
    monkeypatch.setattr(u, '_load_1430_hist', lambda code: daily.iloc[:-1].copy())
    from AshareData.utils.exchanges_utils import a_open
    monkeypatch.setattr(a_open, 'get_trade_date_idx', lambda date: 60)

    def build(code, **kwargs):
        result = u.feature_calc.read_kline('daily', code)
        assert len(result) == 61
        assert result.iloc[-1]['close'] == 11.
        return result, False

    def overlay(code, full, raw, qfq, *args):
        assert len(raw) == len(qfq) == 61
        assert raw.iloc[-1]['close'] == qfq.iloc[-1]['close'] == 11.
        return full.copy(), pd.DataFrame(), None, None

    written = []
    monkeypatch.setattr(u, 'build_merged_feature', build)
    monkeypatch.setattr(u, '_c1430_frame', overlay)
    monkeypatch.setattr(u, 'write_code_pages', lambda root, code, df, force:
                        written.append(df.copy()))
    u.c1430_today_code(code, today, lim_up=(None, None))
    assert len(written) == 2
    assert all(len(df) == 61 and df.iloc[-1]['close'] == 11. for df in written)
