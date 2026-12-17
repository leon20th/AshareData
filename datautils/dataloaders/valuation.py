"""Point-in-time PE history and same-industry comparisons, read only."""
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
import re
import threading

import polars as pl

from .fundamentals import stock_index
from .market_values import finite, date_text, stock_code

_PE_LOCK = threading.Lock()
_UNIVERSE_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _pe_history(path, mtime_ns, size, today):
    frame = (pl.scan_parquet(path)
             .filter(pl.col("date").is_between(int((today - timedelta(days=1095)).strftime("%Y%m%d")),
                                               int(today.strftime("%Y%m%d"))))
             .select(pl.col("code").cast(pl.String), "date", "pe", "pe_ttm")
             .collect())
    return frame.partition_by("code", as_dict=True, include_key=False)


def valuation_history(dataset, code, today):
    path = Path(dataset) / "kline_data/daily_kline_ts/_aux/pe.parquet"
    try:
        aliases = [code, f"sh.{code}", f"sz.{code}", f"bj.{code}", f"{code}.SH", f"{code}.SZ", f"{code}.BJ"]
        stamp = path.stat()
        with _PE_LOCK:
            groups = _pe_history(path, stamp.st_mtime_ns, stamp.st_size, today)
        parts = [groups[(alias,)] for alias in aliases if (alias,) in groups]
        if not parts:
            return {}, []
        rows = (pl.concat(parts).sort("date").unique(subset=["date"], keep="last", maintain_order=True)
                .to_dicts())
        if not rows:
            return {}, []
        latest = rows[-1]
        history = [finite(r["pe_ttm"]) for r in rows if finite(r["pe_ttm"]) is not None and r["pe_ttm"] > 0]
        pe = finite(latest["pe_ttm"])
        percentile = 100 * (sum(v < pe for v in history) + .5 * sum(v == pe for v in history)) / len(history) if pe and pe > 0 and len(history) >= 120 else None
        return {"date": date_text(latest["date"]), "pe": finite(latest["pe"]), "pe_ttm": pe,
                "history_count": len(history), "history_percentile": percentile,
                "source": "Tushare daily_basic / 本地 pe.parquet"}, rows
    except Exception:
        return {}, []


@lru_cache(maxsize=2)
def _market_pe(path, mtime_ns, size, cutoff):
    rows = (pl.scan_parquet(path).filter(pl.col("date") <= cutoff)
            .select(pl.col("code").cast(pl.String), "date", "pe_ttm")
            .sort("date").group_by("code").last().collect().to_dicts())
    return {re.search(r"\d{6}", r["code"]).group(): r for r in rows if re.search(r"\d{6}", r["code"])}


@lru_cache(maxsize=2)
def _industries(today, stamp):
    if isinstance(stamp, Path):
        master = ({"ts_code":code, "industry":industry}
                  for code, (day, _, industry) in stock_index(stamp).items() if day <= today.isoformat())
        status = {"provider":"stock_basic", "error":"", "cache_file":str(stamp/"stocks.parquet")}
    else:
        master, status = [], {"provider": "stock_basic", "error": "缺少行业快照"}
    industries, members = {}, {}
    for row in master:
        industry, code = row.get("industry"), row["ts_code"][:6]
        industries[code] = industry
        if industry:
            members.setdefault(industry, []).append(code)
    return industries, members, status


def add_industry_valuation(valuation, code, dataset, today):
    directory = Path(dataset) / "built_data/fundamentals/current"
    with _UNIVERSE_LOCK:
        industries, members, status = _industries(today, directory.resolve() if directory.exists() else None)
    industry = industries.get(code)
    valuation.update(industry=industry, peer_count=0, industry_percentile=None)
    path = Path(dataset) / "kline_data/daily_kline_ts/_aux/pe.parquet"
    try:
        stamp = path.stat()
        with _PE_LOCK:
            market = _market_pe(str(path), stamp.st_mtime_ns, stamp.st_size, int(today.strftime("%Y%m%d")))
        peers = [market.get(peer) for peer in members.get(industry, ()) if peer != code]
        values = [r["pe_ttm"] for r in peers if r and date_text(r["date"]) == valuation.get("date")
                  and finite(r.get("pe_ttm")) is not None and r["pe_ttm"] > 0]
        pe = valuation.get("pe_ttm")
        valuation["peer_count"] = len(values)
        if pe is not None and pe > 0 and len(values) >= 10:
            valuation["industry_percentile"] = round(100 * (sum(v < pe for v in values) + .5 * sum(v == pe for v in values)) / len(values), 2)
    except (OSError, ValueError, pl.exceptions.PolarsError):
        status = dict(status, error="行业估值样本无法读取")
    return status


def load_valuations(dataset, codes, today, warnings):
    path = dataset / "kline_data" / "daily_kline_ts" / "_aux" / "pe.parquet"
    try:
        aliases = [alias for c in codes for alias in (c, f"sh.{c}", f"sz.{c}", f"bj.{c}", f"{c}.SH", f"{c}.SZ", f"{c}.BJ")]
        frame = (pl.scan_parquet(path).filter(pl.col("code").is_in(aliases)
                 & (pl.col("date") <= int(today.strftime("%Y%m%d"))))
                 .select("code", "date", "pe", "pe_ttm").sort("date")
                 .group_by("code").last().collect())
        result = {}
        for row in frame.to_dicts():
            result[stock_code(row["code"])] = {
                "date": date_text(row["date"]), "pe": finite(row["pe"]), "pe_ttm": finite(row["pe_ttm"]),
                "source": "Tushare daily_basic / daily_kline_ts/_aux/pe.parquet",
            }
        return result
    except Exception as exc:
        warnings.append(f"本地市盈率读取失败（{type(exc).__name__}）")
        return {}
