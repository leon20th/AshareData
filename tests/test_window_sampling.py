"""Kline window geometry, epoch offsets and grouped / ordinary sampling."""

import itertools

import numpy as np
import pytest

import AshareData.dataloader as dl


class Storage:
    code_columns = ("trade_date_idx", "code_idx", "isST")
    _c1430_on = False
    trade_dates = range(500)

    def __init__(self, root):
        self.code_arrays = {}
        self._row_bad_cache = {}
        for i in range(12):
            d = np.arange(400)
            bad = (d == 160) if i == 1 else np.zeros_like(d)
            if i == 2:
                d = d + (d >= 190)
            path = root / f"{i}.npy"
            np.save(path, np.column_stack([d, np.full_like(d, i), bad]).astype(np.float32))
            self.code_arrays[i] = dl._PagedCodeArray([dl._NpyPage(str(path))], [0, 1, 2])

    def _date_to_idx_or_bisect(self, day):
        return day

    def get_next_trade_date(self, day):
        return None

    def lookup_updown(self, dates, code):
        return np.zeros((len(dates), 0)), []

    def lookup_market(self, dates):
        return np.zeros((len(dates), 0)), []


@pytest.fixture
def loaders(tmp_path, monkeypatch):
    storage = Storage(tmp_path)
    monkeypatch.setattr(dl, "_get_storage", lambda config: storage)

    def build(**kwargs):
        options = {
            "config": object(),
            "feature_len": 60,
            "target_horizon": 20,
            "batch_size": 5,
            "split_train_and_val_date": "350",
            "num_workers": 0,
            "pin_memory": False,
        }
        return dl.build_train_and_val_dataloaders(**dict(options, **kwargs))

    return build


@pytest.mark.parametrize("span", [20, 32])
def test_daily_equivalence(loaders, span):
    args = {"group_by_date": True, "train_sample_ratio": 0.42}
    old, _ = loaders(**args, future_span=span)
    new, _ = loaders(**args, H=1, l_H=span - 1)
    assert old.dataset.l_H == new.dataset.l_H == span - 1
    assert new.dataset.total_len == 60 + span
    for key in ("_stock_idx", "_intra_offset", "_sample_dates"):
        np.testing.assert_array_equal(getattr(old.dataset, key), getattr(new.dataset, key))
    for epoch in (0, 7):
        old.dataset.set_epoch(epoch)
        new.dataset.set_epoch(epoch)
        assert list(old.batch_sampler) == list(new.batch_sampler)


@pytest.mark.parametrize("group,sort", [(False, False), (True, False), (False, True)])
@pytest.mark.parametrize("tail", [19, 20])
def test_disjoint_core_and_shared_tail(loaders, group, sort, tail):
    train, val = loaders(H=50, l_H=tail, group_by_date=group, sort_by_date=sort)
    ds = train.dataset
    assert ds.total_len == 110 + tail
    assert val.dataset.total_len == 80 and val.dataset.H == 1
    seen = []
    for epoch in (0, 1, 0):
        ds.set_epoch(epoch)
        batches = list(train.batch_sampler)
        assert sorted(i for b in batches for i in b) == list(range(len(ds)))
        seen.append(ds._intra_offset.copy())
        if group or sort:
            assert all(len(set(ds._sample_dates[b])) == 1 for b in batches)
        if sort:
            assert all(
                ds._sample_dates[l[0]] <= ds._sample_dates[r[0]]
                for l, r in itertools.pairwise(batches)
            )
        keys = set()
        for i in range(len(ds)):
            row = ds[i]
            days = row["trade_date_idx"].long()
            assert days[-1] == ds._sample_dates[i] <= 350
            assert days.diff().eq(1).all() and not row["isST"].any()
            assert days[60:].unfold(0, 20, 1)[:50].shape == (50, 20)
            for day in days[60:110].tolist():
                key = (ds._stock_idx[i], day)
                assert key not in keys
                keys.add(key)
        np.testing.assert_array_equal(np.diff(ds._intra_offset[ds._stock_idx == 0]), 50)
        assert (ds._stock_idx == 0).sum() == 5
        assert (ds._stock_idx == 1).sum() == 3
    np.testing.assert_array_equal(seen[0], seen[2])
    assert not np.array_equal(seen[0], seen[1])


def test_worker_epoch_and_resume(loaders):
    train, _ = loaders(H=50, l_H=19, group_by_date=True, num_workers=1)
    for epoch in (0, 4):
        train.dataset.set_epoch(epoch)
        expected = train.dataset._sample_dates
        for indices, batch in zip(train.batch_sampler, train, strict=True):
            np.testing.assert_array_equal(batch["trade_date_idx"][:, -1], expected[indices])
    other, _ = loaders(H=50, l_H=19, group_by_date=True)
    other.dataset.set_epoch(4)
    other.batch_sampler.skip_batches = 3
    assert list(other.batch_sampler) == list(train.batch_sampler)[3:]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"H": 0},
        {"l_H": -1},
        {"H": 50, "l_H": 18},
        {"H": 50, "l_H": 19, "future_span": 70},
        {"H": 50, "intra_day_repeat": 2},
    ],
)
def test_incompatible_geometry(loaders, kwargs):
    with pytest.raises(ValueError):
        loaders(**kwargs)


def test_only_window_parameters_define_agg20(loaders):
    daily, daily_val = loaders(H=1, l_H=19, target_horizon=None)
    reference, reference_val = loaders(target_horizon=20)
    for actual, expected in [(daily, reference), (daily_val, reference_val)]:
        assert actual.dataset.target_horizon == 20
        assert actual.dataset.total_len == 80
        assert list(actual.batch_sampler) == list(expected.batch_sampler)

    sequence, validation = loaders(H=50, l_H=19, target_horizon=None)
    assert sequence.dataset.total_len == 129
    assert validation.dataset.total_len == 80
    raw = sequence.dataset[0]["trade_date_idx"]
    targets = raw[60:].unfold(0, 20, 1)
    assert targets.shape == (50, 20)
    assert targets[-1, -1] == raw[-1]


def test_ratio_samples_whole_blocks(loaders):
    full, _ = loaders(H=50)
    sub, _ = loaders(H=50, train_sample_ratio=0.5)
    for epoch in (0, 4):
        full.dataset.set_epoch(epoch)
        sub.dataset.set_epoch(epoch)
        for code in range(12):
            a = full.dataset._intra_offset[full.dataset._stock_idx == code]
            b = sub.dataset._intra_offset[sub.dataset._stock_idx == code]
            assert len(b) == max(1, len(a) // 2)
            assert set(b) <= set(a)


def test_each_position_matches_daily_history_and_targets(loaders):
    daily, _ = loaders(target_horizon=20)
    sequence, _ = loaders(H=50, l_H=19)
    ds = daily.dataset
    lookup = dict(zip(zip(ds._stock_idx, ds._sample_dates), range(len(ds))))
    window = sequence.dataset
    window.set_epoch(3)
    for i in range(len(window)):
        raw = window[i]
        for h, end_day in enumerate(raw["trade_date_idx"][79:].long().tolist()):
            original = ds[lookup[window._stock_idx[i], end_day]]
            assert all(raw[key][h : h + 80].equal(values) for key, values in original.items())
