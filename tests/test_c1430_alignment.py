import json

import numpy as np
import pandas as pd
import pytest

from AshareData.datautils.dataloaders.feature_build import feature_calc as f
from AshareData.datautils.dataloaders.feature_build import update_c1430 as u


def _frame(dates):
    return pd.DataFrame({'date': dates, 'close': 10.0, 'm15_1500_close': 10.0})


def _build(monkeypatch, old, source):
    monkeypatch.setattr(f, '_load_anchor', lambda code: (old, old.date.max()))
    monkeypatch.setattr(f, 'read_kline', lambda kind, code:
                        source.copy() if kind == 'daily' else pd.DataFrame())
    monkeypatch.setattr(f, 'build_daily_kline_feature',
                        lambda code, data, latest_date=None:
                        data if latest_date is None else data[data.date > latest_date])
    return f.build_merged_feature('sh.600000')


@pytest.mark.parametrize('new_day', [False, True])
def test_preserve_intraday_tail_until_daily_source_can_replace_it(monkeypatch, new_day):
    old = _frame(['20261211', '20261214'])
    old.loc[1, 'm15_1500_close'] = np.nan
    source = _frame(['20261211'] + (['20261215'] if new_day else []))
    result, _ = _build(monkeypatch, old, source)
    assert result.date.tolist() == ['20261211', '20261214'] + (['20261215'] if new_day else [])


def test_completed_daily_source_replaces_intraday_tail(monkeypatch):
    old = _frame(['20261211', '20261214'])
    old.loc[1, 'm15_1500_close'] = np.nan
    result, _ = _build(monkeypatch, old, _frame(['20261211', '20261214']))
    assert result.date.tolist() == ['20261211', '20261214']
    assert result.m15_1500_close.notna().all()


@pytest.mark.parametrize('page_size,force', [(256, False), (2, True)])
def test_backfill_interior_gap_and_recalculate_following_rows(monkeypatch, page_size, force):
    monkeypatch.setattr(f, 'PAGE_SIZE', page_size)
    old = _frame(['20261210', '20261214', '20261215'])
    old.loc[1:, 'm15_1500_close'] = -1
    source = _frame(['20261210', '20261211', '20261214', '20261215'])
    result, rebuild = _build(monkeypatch, old, source)
    assert result.date.tolist() == source.date.tolist()
    assert result.m15_1500_close.tolist() == [10.0] * 4
    assert rebuild is force


@pytest.mark.parametrize('missing_overlay', [False, True])
def test_today_repairs_misaligned_histories_despite_matching_tail(monkeypatch, tmp_path, missing_overlay):
    code, today = 'sh.600000', '20261215'
    full = pd.DataFrame({'trade_date_idx': np.arange(61), 'close': 10.0,
                         'date': ['20261211'] * 60 + [today], 'code': code})
    roots = [tmp_path / name for name in ('kline', 'kline_1430')]
    for root in roots:
        root.mkdir()
        (root / 'columns.json').write_text(json.dumps({'cols': ['close', 'trade_date_idx']}))
    monkeypatch.setattr(u, 'KLINE_DIR', str(roots[0]))
    monkeypatch.setattr(u, 'KLINE1430_DIR', str(roots[1]))
    daily = full.drop(index=59)
    overlay = full.drop(index=20) if missing_overlay else full
    u.write_code_pages(str(roots[0]), code, daily)
    u.write_code_pages(str(roots[1]), code, overlay)
    raw = pd.DataFrame({'date': ['2026-12-11'] * 60, 'close': 10.0})
    monkeypatch.setattr(u.pd, 'read_csv', lambda *a, **kw: raw.copy())
    monkeypatch.setattr(u, 'read_kline', lambda kind, code:
                        pd.DataFrame({'date': [today], 'time': [1430]}) if kind == 'm15'
                        else raw.copy())
    monkeypatch.setattr(u, 'pseudo_bar', lambda day: (10, 11, 9, 10, 100, 1000))
    monkeypatch.setattr(u, 'build_merged_feature', lambda *a, **kw: (full.copy(), False))
    monkeypatch.setattr(u, '_load_1430_hist', lambda code: overlay.copy())
    calls = []

    def frame(code, df, *args):
        calls.append(len(df))
        return df.copy(), df[['trade_date_idx']].copy(), None, None

    monkeypatch.setattr(u, '_c1430_frame', frame)
    from AshareData.utils.exchanges_utils import a_open
    monkeypatch.setattr(a_open, 'get_trade_date_idx', lambda date: 60)
    ud, start = u.c1430_today_code(code, today, lim_up=(None, None))
    np.testing.assert_array_equal(u._stored_tdis(str(roots[0]), code), np.arange(61))
    np.testing.assert_array_equal(u._stored_tdis(str(roots[1]), code), np.arange(61))
    assert len(calls) == (2 if missing_overlay else 1)
    assert start == (0 if missing_overlay else 60)
    # 再跑保持幂等，已经对齐时才允许走秒退。
    u.c1430_today_code(code, today, lim_up=(None, None))
    assert len(calls) == (2 if missing_overlay else 1)


def test_market_backfill_includes_sealed_pages(monkeypatch, tmp_path):
    root = tmp_path / 'kline_1430'
    root.mkdir()
    cols = ['trade_date_idx', 'code_idx', 'pctChg', 'amount']
    (root / 'columns.json').write_text(json.dumps({'cols': cols}))
    for code, pages in {'a': [[[1, 0, 1, 10], [2, 0, 2, 20]], [[3, 0, 3, 30]]],
                        'b': [[[1, 1, -1, 40], [2, 1, -2, 50]]]}.items():
        (root / code).mkdir()
        for i, page in enumerate(pages):
            np.save(root / code / f'part_{i:05d}.npy', np.array(page, dtype=np.float32))
    monkeypatch.setattr(u, 'ROOT', str(tmp_path))
    monkeypatch.setattr(u, 'KLINE1430_DIR', str(root))
    monkeypatch.setattr(u, 'write_key_rows', lambda name, df, cols: df.set_index('trade_date_idx'))
    result = u._market_from_store(1)['market_c1430']
    assert result.stock_count.to_dict() == {1: 2, 2: 2, 3: 1}
    assert result.amount_sum.to_dict() == {1: 50, 2: 70, 3: 30}


def test_daily_sync_keeps_overlay_aligned_when_source_rolls_back(monkeypatch):
    daily = pd.DataFrame({'trade_date_idx': [1, 2]})
    monkeypatch.setattr(u, '_stored_tail_tdi', lambda *a: 3)
    monkeypatch.setattr(u.pd, 'read_csv', lambda *a, **kw: pd.DataFrame())
    monkeypatch.setattr(u, 'read_kline', lambda *a: pd.DataFrame())
    monkeypatch.setattr(u, '_c1430_frame', lambda *a: (daily, daily, None, None))
    written = []
    monkeypatch.setattr(u, 'write_code_pages', lambda root, code, df, rebuild:
                        written.append(df.trade_date_idx.tolist()))
    _, start = u.c1430_sync_code('sh.600000', daily)
    assert written == [[1, 2]]
    assert start == 2


@pytest.mark.parametrize('daily_writer', [False, True])
def test_full_tail_is_rewritten_before_becoming_sealed(monkeypatch, tmp_path, daily_writer):
    code = 'sh.600000'
    (tmp_path / 'columns.json').write_text(json.dumps({'cols': ['close', 'trade_date_idx']}))
    if daily_writer:
        from AshareData.datautils.dataloaders.feature_build import build_all_feature as b
        monkeypatch.setattr(b, 'PAGE_SIZE', 2)
        monkeypatch.setattr(b, 'code_dir', lambda code: str(tmp_path / code))
        monkeypatch.setattr(b, 'part_path', lambda code, k: str(tmp_path / code / f'part_{k:05d}.npy'))
        monkeypatch.setattr(b, 'part_glob', lambda code: str(tmp_path / code / 'part_*.npy'))
        write = lambda df: b._write_pages(code, df)
    else:
        monkeypatch.setattr(u, 'PAGE_SIZE', 2)
        write = lambda df: u.write_code_pages(str(tmp_path), code, df)
    write(pd.DataFrame({'trade_date_idx': [1, 3], 'close': [10, 30]}))
    write(pd.DataFrame({'trade_date_idx': [1, 2, 3], 'close': [10, 20, 30]}))
    np.testing.assert_array_equal(u._stored_tdis(str(tmp_path), code), [1, 2, 3])
    # 只修订原满尾页的值、日期不变，也必须在跨页时生效。
    write(pd.DataFrame({'trade_date_idx': [1, 2, 3, 4], 'close': [10, 20, 30, 40]}))
    write(pd.DataFrame({'trade_date_idx': [1, 2, 3, 4, 5], 'close': [10, 20, 30, 41, 50]}))
    assert np.load(tmp_path / code / 'part_00001.npy')[-1, 0] == 41


@pytest.mark.parametrize('dates1430', [[1, 2, 4], [1, 2, 3]])
def test_loader_checks_dates_even_when_lengths_match(monkeypatch, tmp_path, dates1430):
    from AshareData import dataloader as dl
    code = 'sh.600000'
    (tmp_path / 'meta.json').write_text('{}')
    for kind, dates in [('kline', [1, 2, 3]), ('kline_1430', dates1430)]:
        root = tmp_path / kind
        (root / code).mkdir(parents=True)
        (root / 'columns.json').write_text(json.dumps({'cols': ['trade_date_idx', 'close']}))
        np.save(root / code / 'part_00000.npy',
                np.column_stack([dates, [10, 20, 30]]).astype(np.float32))
    monkeypatch.setattr(dl._KlineDataStorage, 'load_extra_data', lambda self: None)
    cfg = dl.KlineDataConfig(data_dir=str(tmp_path), loader_root=str(tmp_path),
                            feature_len=1, special_codes=[code], use_c1430=True,
                            need_cols=['trade_date_idx', 'close'])
    if dates1430 != [1, 2, 3]:
        with pytest.raises(RuntimeError, match='日期不对齐'):
            dl._KlineDataStorage(config=cfg)
    else:
        assert len(dl._KlineDataStorage(config=cfg).code_arrays[code]) == 3
