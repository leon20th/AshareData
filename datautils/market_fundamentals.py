"""Daily Tushare inputs for the local six-category fundamental report."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import json
import os
import sys
import threading
import time

import requests

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from zoneinfo import ZoneInfo
from tempfile import NamedTemporaryFile
from AshareData.datautils.dataloaders import fundamentals

ROOT = Path(__file__).resolve().parents[2]
CN_TZ = ZoneInfo("Asia/Shanghai")
CACHE = fundamentals.DATASET / "scrap_data/tushare_fundamentals"
_SCHEMA = 1


def _atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as temp:
        json.dump(data, temp, ensure_ascii=False, allow_nan=False)
    os.replace(temp.name, path)


def _token():
    token = os.environ.get("TUSHARE_TOKEN", "").strip()
    path = ROOT / "AshareData/.keys/.tushare_token"
    return token or (path.read_text().strip() if path.exists() else "")


TODAY = datetime.now(CN_TZ).date()
DAY = TODAY.isoformat()


class Client:
    def __init__(self, gap=.15, resume=False):
        self.resume = resume
        self.gap = gap
        self.token = _token()
        if not self.token:
            raise RuntimeError("Tushare token 未配置")
        self.lock = threading.Lock()
        self.local = threading.local()
        self.next_request = 0
        self.requests = 0

    def query(self, api, params, fields=""):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        for attempt in range(5):
            with self.lock:
                time.sleep(max(0, self.next_request-time.monotonic()))
                self.next_request = time.monotonic()+self.gap
                self.requests += 1
            try:
                response = self.local.session.post("https://api.tushare.pro",
                    json=dict(api_name=api, params=params, fields=fields, token=self.token),
                    timeout=(5, 35))
                response.raise_for_status()
                data = response.json()
                if data.get("code") == 0:
                    payload = data["data"]
                    return [dict(zip(payload["fields"], r)) for r in payload["items"]]
                if "每分钟" in str(data.get("msg")):
                    with self.lock:
                        self.next_request = time.monotonic()+61
                else:
                    raise RuntimeError(f"{api} 调用失败 code={data.get('code')}")
            except (requests.RequestException, ValueError, KeyError, TypeError):
                time.sleep(2**attempt)
        raise RuntimeError(f"{api} 重试后仍失败")

    def pages(self, api, params, fields="", size=1000):
        rows = []
        while True:
            page = self.query(api, dict(params, limit=size, offset=len(rows)), fields)
            if not page:
                return rows
            if rows and page == rows[-len(page):]:
                raise RuntimeError(f"{api} 重复分页")
            rows.extend(page)
            if len(page) < size:
                return rows


def save(provider, code, rows):
    path = CACHE / provider / (code + ".json")
    _atomic(path, dict(schema=_SCHEMA, checked_date=DAY, fetched_at=datetime.now(CN_TZ).isoformat(),
                       rows=rows, source="Tushare"))


def read(provider, code):
    try:
        return json.loads((CACHE / provider / (code + ".json")).read_text())
    except (OSError, ValueError):
        return {}


def universe(client):
    master = client.query("stock_basic", {"list_status":"L"}, "ts_code,industry,list_date")
    if len({r["ts_code"] for r in master}) < 4000:
        raise RuntimeError("上市股票清单不完整")
    save("stock_basic", "_universe", master)
    return {r["ts_code"] for r in master}


def audits(client, codes, full=False):
    todo = []
    for code in sorted(codes):
        old = read("fina_audit", code)
        if old.get("checked_date") == DAY and not old.get("error"):
            continue
        if full or not old or old.get("error") or audit_due(code, old):
            todo.append(code)
    print("审计待更新", len(todo), flush=True)
    def fetch(code):
        try:
            rows = client.query("fina_audit", {"ts_code": code, "limit": 1000})
            save("fina_audit", code, rows)
        except RuntimeError:
            return code
    failed = []
    with ThreadPoolExecutor(6) as pool:
        for i, result in enumerate(pool.map(fetch, todo), 1):
            if result:
                failed.append(result)
            if i % 250 == 0:
                print("审计", i, "/", len(todo), "失败", len(failed), flush=True)
    if failed:
        raise RuntimeError(f"审计失败 {len(failed)} 只，示例 {failed[:5]}")


PARTS = ROOT / "AshareData/dataset/built_data/fundamentals"
DIV_FIELDS = "ts_code,end_date,ann_date,div_proc,cash_div_tax,record_date,ex_date,pay_date,imp_ann_date"


def partition(client, api, params, fields, refresh=False, size=1000):
    key = "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
    path = CACHE / api / (key + ".json")
    if path.exists() and (not refresh or client.resume):
        saved = json.loads(path.read_text())
        if not refresh or saved["date"] == DAY:
            return saved["rows"]
    rows = client.pages(api, params, fields, size)
    if any(not row.get("ts_code") for row in rows):
        raise ValueError(f"{api} 返回无股票代码")
    _atomic(path, dict(date=DAY, rows=rows))
    return rows


def dividends(client, full):
    # The payout rule uses the most recent annual report up to 550 days old.
    first = (TODAY-timedelta(days=550)).replace(month=12, day=31)
    start = first + timedelta(days=1)
    start = min(start, TODAY-timedelta(days=365))
    last = read("build", "market").get("checked_date")
    since = (max(start, datetime.fromisoformat(last).date()-timedelta(days=7))
             if last and not full else TODAY-timedelta(days=7))
    dates = [TODAY-timedelta(days=i) for i in range((TODAY-start).days+1)]
    def fetch(day):
        params = {"ann_date":day.strftime("%Y%m%d")}
        return partition(client, "dividend", params, DIV_FIELDS, full or day >= since, 2000)
    rows = {}
    with ThreadPoolExecutor(4) as pool:
        for i, part in enumerate(pool.map(fetch, dates), 1):
            for r in part:
                rows[(r["ts_code"], r["end_date"], r["ann_date"], r["div_proc"], r["ex_date"])] = r
            if i % 100 == 0:
                print("分红公告日", i, "/", len(dates), flush=True)
    # Later implementations may refer to an old proposal. Persist them across runs.
    for day in dates:
        params = {"imp_ann_date":day.strftime("%Y%m%d")}
        path = CACHE / "dividend" / ("imp_ann_date-" + params["imp_ann_date"] + ".json")
        if day < since and (full or not path.exists()):
            continue
        for r in partition(client, "dividend", params, DIV_FIELDS, day >= since, 2000):
            rows[(r["ts_code"], r["end_date"], r["ann_date"], r["div_proc"], r["ex_date"])] = r
    return list(rows.values())


FIN_FIELDS = {
    "eps":"EPSJB", "profit_dedt":"KCFJCXSYJLR", "dt_netprofit_yoy":"KCFJCXSYJLRTZ",
    "tr_yoy":"TOTALOPERATEREVETZ", "debt_to_assets":"ZCFZL", "current_ratio":"LD",
    "grossprofit_margin":"XSMLL", "assets_turn":"TOAZZL", "arturn_days":"YSZKZZTS",
}
COMMON = "ts_code,ann_date,end_date,update_flag"
STATEMENT = COMMON + ",f_ann_date,report_type,comp_type"
FIELDS = {
    "fina_indicator_vip":COMMON + "," + ",".join(FIN_FIELDS),
    "income_vip":STATEMENT + ",total_revenue,basic_eps",
    "cashflow_vip":STATEMENT + ",n_cashflow_act",
    "forecast_vip":"ts_code,ann_date,end_date,type,p_change_min,p_change_max,net_profit_min,net_profit_max,summary,change_reason",
}
COMPANIES = {"1":"一般企业","2":"银行","3":"保险","4":"证券","7":"多元金融"}


def quarter(offset):
    year, q = divmod(TODAY.year*4+(TODAY.month-1)//3+offset, 4)
    return str(year) + ("0331","0630","0930","1231")[q]


def statements(client, full):
    for offset in range(-8, 2):
        period = quarter(offset)
        for api, fields in FIELDS.items():
            if offset > 0 and api != "forecast_vip":
                continue
            params = {"period":period}
            if api in ("income_vip", "cashflow_vip"):
                params["report_type"] = "1"
            size = 1000 if api == "forecast_vip" else 3000
            # Q4 filings still arrive during Q2. Recheck older revisions on a
            # rotating schedule so a missed run cannot freeze an old quarter.
            refresh = full or offset >= -2 or TODAY.toordinal() % 7 == (-offset-3)
            rows = partition(client, api, params, fields, refresh, size)
            print(api, period, len(rows), flush=True)
            yield api, rows


def local_ratios(day):
    """Reuse the all-market daily_basic projection produced by the daily K-line job."""
    import polars as pl
    path = ROOT / "AshareData/dataset/kline_data/daily_kline_ts/_aux/pe.parquet"
    if not path.exists():
        return []
    frame = pl.scan_parquet(path)
    if not {"pb","ps_ttm"}.issubset(frame.collect_schema().names()):
        return []
    df = frame.filter(pl.col("date")==int(day)).collect()
    if len(df) < 4000 or df["pb"].drop_nulls().is_empty():
        return []
    return [{"ts_code":code[3:]+"."+code[:2].upper(), "trade_date":day, "pe":pe,
             "pe_ttm":ttm,"pb":pb,"ps_ttm":ps}
            for code, pe, ttm, pb, ps in df.select("code","pe","pe_ttm","pb","ps_ttm").iter_rows()]


def market_data(client, full):
    # Suspensions and holidays can leave the latest trading date empty.
    for api, field, fields in (
        ("daily_basic","trade_date","ts_code,trade_date,pe,pe_ttm,pb,ps_ttm"),
        ("pledge_stat","end_date","ts_code,end_date,pledge_count,pledge_ratio,total_share"),
    ):
        for i in range(31):
            day = TODAY-timedelta(days=i)
            if api == "daily_basic" and day.weekday() >= 5:
                continue
            params = {field:day.strftime("%Y%m%d")}
            rows = local_ratios(params[field]) if api == "daily_basic" and not full else []
            if not rows:
                rows = partition(client, api, params, fields, full or i < 8,
                                 1000 if api == "pledge_stat" else 6000)
            if rows:
                print(api, day, len(rows), flush=True)
                yield api, rows
                break
        else:
            raise RuntimeError(f"{api} 近一个月无可用数据")


def audit_due(code, old):
    """Refresh after an annual report or audit correction, with a periodic retry."""
    checked = old.get("checked_date")
    if not checked:
        return True
    # Spread the monthly safety refresh across trading and non-trading days.
    age = (TODAY - datetime.fromisoformat(checked).date()).days
    if age >= 30 or (age >= 7 and TODAY.toordinal() % 23 == int(code[:6]) % 23):
        return True
    path = ROOT / "AshareData/dataset/scrap_data/cninfo/stock" / (code[:6] + ".json")
    try:
        if datetime.fromtimestamp(path.stat().st_mtime, CN_TZ).date().isoformat() < checked:
            return False
        for item in json.loads(path.read_text()):
            title = item.get("announcementTitle") or ""
            if any(w in title for w in ("年度报告", "审计报告", "审计意见", "会计差错")):
                stamp = datetime.fromtimestamp(float(item["announcementTime"])/1000, CN_TZ)
                if stamp.date().isoformat() >= checked:
                    return True
    except (OSError, KeyError, TypeError, ValueError):
        return False
    return False


def disclosed(row):
    return max(row.get("ann_date") or "", row.get("f_ann_date") or "")


def financial_rows(parts, cutoff):
    # Select a single known consolidated statement per company/period. Do not
    # combine a quarter-only income statement with cumulative cash flow.
    selected = defaultdict(dict)
    for api, rows in parts:
        for r in rows:
            day = disclosed(r)
            if not day or day > cutoff or not r.get("end_date") or r["end_date"] > cutoff:
                continue
            if api != "fina_indicator_vip" and str(r.get("report_type")) != "1":
                continue
            group = selected[r["ts_code"], r["end_date"]]
            prev = group.get(api)
            if not prev or (day, str(r.get("update_flag"))) > (disclosed(prev), str(prev.get("update_flag"))):
                group[api] = r
    for (code, period), group in selected.items():
        metrics = group.get("fina_indicator_vip", {})
        income = group.get("income_vip", {})
        cash = group.get("cashflow_vip", {})
        kind = income.get("comp_type") or cash.get("comp_type")
        row = {target:metrics.get(key) for key, target in FIN_FIELDS.items()}
        row.update(REPORT_DATE=period, NOTICE_DATE=max(map(disclosed, group.values())),
                   TOTALOPERATEREVE=income.get("total_revenue"), NETCASH_OPERATE_PK=cash.get("n_cashflow_act"),
                   ORG_TYPE=COMPANIES.get(str(kind), "类型待核实"), SOURCE="Tushare",
                   ts_code=code)
        if row["EPSJB"] is None:
            row["EPSJB"] = income.get("basic_eps")
        yield row


def assemble(codes, financial, daily, divs):
    result = {c:{k:[] for k in ("finance","forecast","dividend","daily_basic","pledge_stat","fina_audit")}
              for c in codes}
    def add(key, rows):
        for row in rows:
            if row["ts_code"] in result:
                result[row["ts_code"]][key].append(row)
    statements_only = []
    for api, rows in financial:
        if api == "forecast_vip":
            add("forecast", rows)
        else:
            statements_only.append((api, rows))
    add("finance", financial_rows(statements_only, TODAY.strftime("%Y%m%d")))
    for api, rows in daily:
        add(api, rows)
    add("dividend", divs)
    for code, tables in result.items():
        audit = read("fina_audit", code)
        if audit.get("error") or "rows" not in audit:
            raise RuntimeError(f"{code} 审计资料采集未完成")
        tables["fina_audit"] = audit["rows"]
        for rows in tables.values():
            rows.sort(key=lambda r: (r.get("REPORT_DATE") or r.get("end_date") or "",
                                     r.get("ann_date") or "", str(r.get("div_proc") or "")), reverse=True)
    return result


def publish(result):
    coverage = {key:sum(bool(t[key]) for t in result.values()) for key in next(iter(result.values()))}
    print("上市股票", len(result), "各类有记录股票", coverage, flush=True)
    if any(coverage[k] < len(result)*.85 for k in ("finance", "daily_basic")):
        raise RuntimeError("财务数据或估值覆盖异常，保留原数据库")
    prior = read("build", "market").get("rows") or []
    if prior:
        for name, n in coverage.items():
            if n < prior[0].get(name, 0) * .7:
                raise RuntimeError(f"{name} 覆盖显著下降，保留上一版")
    master = {r["ts_code"][:6]:r.get("industry") for r in read("stock_basic", "_universe").get("rows", [])}
    fundamentals.publish(PARTS, result, DAY, master)
    save("build", "market", [coverage])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="全市场重新拉取各报告期和分红，复用当天审计")
    parser.add_argument("--resume", action="store_true", help="复用本日已成功下载的分区")
    args = parser.parse_args()
    started = time.monotonic()
    client = Client(resume=args.resume)
    codes = universe(client)
    full = args.full or not (PARTS / "stocks.parquet").exists()
    daily = list(market_data(client, full))
    financial = list(statements(client, full))
    divs = dividends(client, full)
    audits(client, codes, full)
    publish(assemble(codes, financial, daily, divs))
    print(f"基本面更新完成 · {client.requests} 次请求 · {time.monotonic()-started:.1f} 秒")


if __name__ == "__main__":
    main()
