"""只读巨潮公告索引、历史专项摘录和新浪正文。"""
from contextlib import closing
from datetime import date, datetime, timedelta
import gzip
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from zoneinfo import ZoneInfo

from .market_values import clean_text, finite

CN_TZ = ZoneInfo("Asia/Shanghai")


def announcement_index(dataset, code, today):
    path = Path(dataset) / "scrap_data/cninfo/stock" / f"{code}.json"
    try:
        items = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(items, list):
            raise ValueError()
    except (OSError, ValueError):
        return [], "本地全公告索引缺失"
    seen, result = set(), []
    def timestamp(item):
        return (finite(item.get("announcementTime")) or 0) if isinstance(item, dict) else 0
    for item in sorted(items, key=timestamp, reverse=True):
        if not isinstance(item, dict):
            continue
        try:
            day = datetime.fromtimestamp(float(item["announcementTime"]) / 1000, CN_TZ).date()
        except (KeyError, TypeError, ValueError, OverflowError, OSError):
            continue
        if not today - timedelta(days=550) <= day <= today:
            continue
        title = clean_text(item.get("announcementTitle"), 500)
        identity = str(item.get("announcementId") or title)
        if identity in seen:
            continue
        seen.add(identity)
        adjunct = str(item.get("adjunctUrl") or "")
        url = "https://static.cninfo.com.cn/" + adjunct if re.fullmatch(r"finalpage/[\w./-]+\.pdf", adjunct, re.I) else ""
        result.append({"id": identity, "source_id": f"公告-{code}-{identity}", "title": title, "date": day.isoformat(),
                       "url": url, "evidence_level": "公告标题与原文链接；未做正文事实核验，不直接计分"})
    return sorted(result, key=lambda r: (r["date"], r["id"]), reverse=True), ""


def attach_sina(dataset, announcements, asof, warnings):
    path = Path(dataset) / "scrap_data/sina_ann/history_20200101/ann.sqlite"
    if not path.exists():
        return
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=1)) as db:
            for ann in announcements:
                if ann.get("text") or not 0 <= (asof - date.fromisoformat(ann["date"])).days <= 180:
                    continue
                row = db.execute(
                    """select body from docs join base using(id)
                    where id=? and day<=? and error='' and chars>=100""",
                    (ann["id"], asof.isoformat()),
                ).fetchone()
                if row:
                    text = gzip.decompress(row[0]).decode()
                    ann.update(
                        text=text[:3500], evidence_level="新浪公告文本摘录 · 最多3500字，未核对附件"
                    )
    except (sqlite3.Error, OSError, ValueError) as exc:
        warnings.append("新浪正文暂不可用 · " + type(exc).__name__)


def attach_risk_body(dataset, ann):
    if not re.fullmatch(r'https://static\.cninfo\.com\.cn/finalpage/[\w./-]+\.pdf', ann.get('url', ''), re.I):
        return
    key = hashlib.sha256((str(ann['id']) + ann['url']).encode()).hexdigest()
    path = Path(dataset) / 'scrap_data/cninfo/risk_bodies' / (key + '.json')
    try:
        saved = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        saved = {}
    ann.update({k: v for k, v in saved.items() if k != 'checked_date'})
