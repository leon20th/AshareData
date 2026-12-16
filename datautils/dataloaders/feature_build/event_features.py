"""Sparse close-of-day event features. Use a one-session lag for intraday models."""

from bisect import bisect_left
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from AshareData.datautils.dataloaders.feature_build.news_features import _iter_news
from AshareData.datautils.event_model import OUT, VERSION, load, signature
from AshareData.utils.exchanges_utils.a_open import (
    get_trade_date_idx,
    get_trade_date_list,
)
from AshareData.utils.exchanges_utils.stock_utils import get_code_idx

KEYS = ["trade_date_idx", "code_idx"]
EVENT_COLUMNS = [
    "ev_legal",
    "ev_crisis",
    "ev_clarify",
    "ev_earn_down",
    "ev_earn_up",
    "ev_business",
    "ev_capital",
    "ev_policy",
    "ev_other",
    "ev_neg",
    "ev_neutral",
    "ev_pos",
    "ev_count",
]
EVENT_PATH = OUT.parent / "misc/event_text_features.parquet"
code_index = lru_cache(None)(get_code_idx)


def assign_close(ts, closes):
    i = bisect_left(closes, ts)
    return closes[i] if i < len(closes) else None


def build_event_features(full=False):
    if not (OUT / f"{VERSION}-2024.npz").exists():
        raise FileNotFoundError("Missing local event model")
    closes = [datetime.strptime(d, "%Y%m%d").replace(hour=15) for d in sorted(get_trade_date_list())]
    now = datetime.now(timezone(timedelta(hours=8))).replace(tzinfo=None)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    first = datetime(2021, 1, 1)
    prior = None
    if not full and EVENT_PATH.exists():
        prior = pd.read_parquet(EVENT_PATH)
        last = int(prior.trade_date_idx.max())
        last_day = next(d for d in closes if get_trade_date_idx(d.strftime("%Y%m%d")) == last)
        first = max(first, last_day - timedelta(days=8))
        prior = prior[
            prior.trade_date_idx < get_trade_date_idx(assign_close(first, closes).strftime("%Y%m%d"))
        ]
    start = (first - timedelta(days=15)).strftime("%Y%m%d")
    end = today.strftime("%Y%m%d")
    acc = {}
    seen = set()
    for src, records in groupby(_iter_news(start, end), key=lambda it: it[2]):
        batch = []

        def flush():
            if not batch:
                return
            model = load(min(batch[0][0].year - 1, 2024))
            cats, tones = model.predict([t for _, _, t in batch])
            for (day, ids, _), pred in zip(batch, np.hstack((cats, tones))):
                d = get_trade_date_idx(day.strftime("%Y%m%d"))
                for idx in ids:
                    key = (d, idx)
                    if key not in acc:
                        acc[key] = np.zeros(13, np.float32)
                    row = acc[key]
                    np.maximum(row[:-1], pred, out=row[:-1])
                    row[-1] += 1
            batch.clear()

        for ts, codes, _, _, text in records:
            if not codes or not text:
                continue
            day = assign_close(ts, closes)
            if not day or day < first or day > now:
                continue
            sig = signature(text)
            ids = []
            for code in set(codes):
                idx = code_index(code)
                key = (day, idx, sig)
                if idx >= 0 and sig and key not in seen:
                    ids.append(idx)
                    seen.add(key)
            if ids:
                if batch and (day.year != batch[0][0].year or len(batch) >= 2048):
                    flush()
                batch.append((day, ids, text))
        flush()
        print("[events]", src, len(acc), flush=True)
    if not acc:
        return
    df = pd.DataFrame.from_dict(acc, orient="index", columns=EVENT_COLUMNS)
    df.index = pd.MultiIndex.from_tuples(df.index, names=KEYS)
    df = df.reset_index()
    df.ev_count = np.log1p(df.ev_count.clip(upper=20)) / np.log(21)
    df[EVENT_COLUMNS] = df[EVENT_COLUMNS].astype("float32")
    if prior is not None:
        df = pd.concat([prior, df])
    df = df.sort_values(KEYS).reset_index(drop=True)
    if df.duplicated(KEYS).any() or not np.isfinite(df[EVENT_COLUMNS]).all().all():
        raise ValueError("Invalid event panel")
    import tempfile

    with tempfile.NamedTemporaryFile(dir=EVENT_PATH.parent, delete=False) as tmp:
        df.to_parquet(tmp.name, index=False)
        Path(tmp.name).replace(EVENT_PATH)
    return df


def join_event_features(panel, *, lag=1):
    """Opt-in left join for a base model. Zero vector means no covered stock news."""
    if not isinstance(lag, int) or lag < 0:
        raise ValueError("lag must be a nonnegative session count")
    if set(EVENT_COLUMNS).intersection(panel.columns):
        raise ValueError("event columns already present")
    events = pd.read_parquet(EVENT_PATH, columns=KEYS + EVENT_COLUMNS)
    events["trade_date_idx"] += lag
    result = panel.merge(events, on=KEYS, how="left", validate="many_to_one")
    result.index = panel.index
    result[EVENT_COLUMNS] = result[EVENT_COLUMNS].fillna(0.0).astype("float32")
    return result


if __name__ == "__main__":
    build_event_features(full=True)
