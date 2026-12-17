"""Versioned financial observations shared by Lushan and model loaders."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading

import polars as pl

DATASET = Path(__file__).resolve().parents[2] / "dataset"
TABLES = {"finance": "finance", "fina_audit": "audit", "dividend": "dividend",
          "forecast": "forecast", "pledge_stat": "pledge", "daily_basic": "valuation"}
META = ["code", "observed_from", "observed_until"]
_LOCK = threading.Lock()


def digest(data):
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def feature_row(code, tables, day):
    cutoff = day.replace("-", "")
    def latest(key, date_field):
        return next((r for r in tables[key] if r.get(date_field) and
                     r[date_field].replace("-", "")[:8] <= cutoff), {})

    f = latest("finance", "NOTICE_DATE")
    val = latest("daily_basic", "trade_date")
    audit = latest("fina_audit", "ann_date")
    pledge = latest("pledge_stat", "end_date")
    forecast = latest("forecast", "ann_date")
    dividends = [r for r in tables["dividend"] if r.get("div_proc") == "实施"
                 and r.get("imp_ann_date") and r["imp_ann_date"] <= cutoff
                 and r.get("pay_date") and r["pay_date"] <= cutoff]
    return dict(code=code, asof=day, period=f.get("REPORT_DATE"), disclosed=f.get("NOTICE_DATE"),
                trade_date=val.get("trade_date"), pe=val.get("pe"), pe_ttm=val.get("pe_ttm"),
                pb=val.get("pb"), ps_ttm=val.get("ps_ttm"), revenue=f.get("TOTALOPERATEREVE"),
                profit_dedt=f.get("KCFJCXSYJLR"), operating_cashflow=f.get("NETCASH_OPERATE_PK"),
                revenue_yoy=f.get("TOTALOPERATEREVETZ"), profit_dedt_yoy=f.get("KCFJCXSYJLRTZ"),
                debt_to_assets=f.get("ZCFZL"), current_ratio=f.get("LD"), gross_margin=f.get("XSMLL"),
                assets_turn=f.get("TOAZZL"), receivable_days=f.get("YSZKZZTS"), eps=f.get("EPSJB"),
                audit_standard=None if not audit.get("audit_result") else int(
                    audit["audit_result"] in ("标准无保留意见", "标准的无保留意见")),
                pledge_ratio=pledge.get("pledge_ratio"), pledge_date=pledge.get("end_date"),
                forecast_min=forecast.get("p_change_min"), forecast_max=forecast.get("p_change_max"),
                last_dividend=max(dividends, key=lambda r: r["pay_date"], default={}).get("cash_div_tax"))


def _write_history(target, old, name, rows, changed, day):
    # Intervals are [observed_from, observed_until). A rerun replaces only today's observations.
    fresh = pl.DataFrame(rows, infer_schema_length=None,
                         schema_overrides={k: pl.String for k in META}) if rows else pl.DataFrame(
                             schema={k: pl.String for k in META})
    if old:
        previous = pl.read_parquet(old / name)
        mask = pl.col("code").is_in(list(changed)) & pl.col("observed_until").is_null()
        previous = previous.filter(~(mask & (pl.col("observed_from") == day))).with_columns(
            pl.when(mask).then(pl.lit(day)).otherwise(pl.col("observed_until")).alias("observed_until"))
        fresh = pl.concat([previous, fresh], how="diagonal_relaxed")
    fresh.write_parquet(target / name, compression="zstd")


def publish(root, result, day, master):
    """Write an entire generation before atomically switching the current pointer."""
    root.mkdir(exist_ok=True, parents=True)
    import fcntl
    root = root.resolve()
    with (root / ".publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _publish_locked(root, result, day, master)


def _publish_locked(root, result, day, master):
    link = root / "current"
    old = link.resolve(strict=True) if link.exists() else None
    prior = {}
    if old:
        prior = {r["code"]:r for r in pl.read_parquet(old / "stocks.parquet").iter_rows(named=True)}
        if any(r["asof"] > day for r in prior.values()):
            raise ValueError("不能用早期数据覆盖新版基本面")
    stage = Path(tempfile.mkdtemp(dir=root, prefix=".snapshot-"))
    try:
        by_code = {ts[:6]: tables for ts, tables in sorted(result.items())}
        if len(by_code) != len(result):
            raise ValueError("股票代码重复")
        index = {}
        for code, tables in by_code.items():
            index[code] = dict(code=code, asof=day, digest=digest(tables), industry=master.get(code),
                               **{k:digest(tables[k]) for k in TABLES})
        pl.DataFrame(list(index.values()), infer_schema_length=None).write_parquet(stage/"stocks.parquet")
        for key, table in TABLES.items():
            changed = {c for c in prior.keys() | index.keys()
                       if prior.get(c, {}).get(key) != index.get(c, {}).get(key)}
            rows = [dict(row, code=c, observed_from=day, observed_until=None)
                    for c in sorted(changed & by_code.keys()) for row in by_code[c][key]]
            _write_history(stage, old, table+".parquet", rows, changed, day)
        panel = pl.DataFrame([feature_row(c, tables, day) for c, tables in by_code.items()],
                             infer_schema_length=None)
        if old:
            earlier = pl.read_parquet(old/"features.parquet").filter(pl.col("asof") < day)
            panel = pl.concat([earlier, panel], how="vertical_relaxed")
        panel.write_parquet(stage/"features.parquet", compression="zstd")
        for file in stage.glob("*.parquet"):
            public = root / file.name
            if not public.is_symlink():
                public.symlink_to(Path("current") / file.name)
        temp = root / (stage.name+".link")
        temp.symlink_to(stage.name)
        os.replace(temp, link)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    # Keep one previous generation for readers which already resolved the pointer.
    for path in root.glob(".snapshot-*"):
        if not path.is_symlink() and path.is_dir() and path not in (old, stage):
            shutil.rmtree(path, ignore_errors=True)


def current(dataset):
    return (Path(dataset)/"built_data/fundamentals/current").resolve(strict=True)


@lru_cache(maxsize=2)
def stock_index(directory):
    return {r["code"]:(r["asof"], r["digest"], r["industry"])
            for r in pl.read_parquet(directory/"stocks.parquet").iter_rows(named=True)}


@lru_cache(maxsize=1)
def _tables(directory):
    frames = {}
    for k, name in TABLES.items():
        frame = pl.read_parquet(directory/(name+".parquet")).filter(pl.col("observed_until").is_null())
        frame = frame.sort("code", maintain_order=True)
        ranges = {}
        offset = 0
        for code, n in frame.group_by("code", maintain_order=True).len().iter_rows():
            ranges[code] = (offset, n)
            offset += n
        frames[k] = frame.drop(META), ranges
    return frames


def market_snapshot(dataset, code, today, *, metadata_only=False):
    try:
        path = current(dataset)
    except FileNotFoundError:
        return None
    with _LOCK:
        entry = stock_index(path).get(code)
        if not entry or entry[0] > today.isoformat():
            return None
        if metadata_only:
            return entry[:2]
        frames = _tables(path)
    return (*entry[:2], {k:frame.slice(*ranges[code]).to_dicts() if code in ranges else []
                         for k, (frame, ranges) in frames.items()})


def scan_features(dataset=DATASET, *, before=None):
    """Daily snapshots; pass a trading date to exclude observations from that day and later."""
    panel = pl.scan_parquet(current(dataset)/"features.parquet")
    if before is not None:
        panel = panel.filter(pl.col("asof") < before.isoformat())
    return panel
