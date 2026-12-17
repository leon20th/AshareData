"""Daily exact substring postings. Missing or changed inputs use the original reader."""
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timedelta
from functools import lru_cache
import gzip
import sqlite3
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import threading
from bisect import bisect_right
from zoneinfo import ZoneInfo
from AshareData.datautils.dataloaders.fundamentals import DATASET
from AshareData.datautils.dataloaders.market_values import clean_text
from AshareData.datautils.risk_signals import RISK, SIGNAL, candidate
CN_TZ = ZoneInfo("Asia/Shanghai")
from AshareData.datautils.event_model import classify

FOLDERS = ("news_cls", "news_em724")


_NEWS_LOCK = threading.Lock()


@lru_cache(maxsize=128)
def _news_day(path, mtime_ns, size, body_limit):
    items = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError("非新闻列表")
    rows, starts, corpus = [], [], []
    offset = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        title = clean_text(item.get("title"))
        body = clean_text(item.get("content") or item.get("summary") or item.get("brief"), body_limit)
        tags = clean_text([item.get("subjects"), item.get("plate_list"), item.get("stock_list"), item.get("stockList")])
        text = title + body + tags
        starts.append(offset)
        offset += len(text) + 1
        corpus.append(text)
        rows.append((title, body, str(item.get("id") or item.get("code") or "")))
    return rows, starts, "\0".join(corpus)


def _news_matches(path, kws, body_limit):
    stamp = path.stat()
    with _NEWS_LOCK:
        rows, starts, text = _news_day(path, stamp.st_mtime_ns, stamp.st_size, body_limit)
    hits = set()
    for word in kws:
        pos = text.find(word)
        while pos >= 0:
            index = bisect_right(starts, pos) - 1
            hits.add(index)
            if index + 1 == len(rows):
                break
            pos = text.find(word, starts[index + 1])
    return [rows[i] for i in sorted(hits)]


def load_news(dataset, keywords, names, today, warnings, limit=60, *, priority=None):

    kws = [str(k) for k in [*keywords, *names] if len(str(k)) >= 2]
    from AshareData.datautils.event_model import signature
    indexed = lookup(dataset, today, kws) if priority else None
    out, seen = [], set()
    for folder, source in (("news_cls", "财联社"), ("news_em724", "东方财富")):
        directory = dataset / "scrap_data" / folder
        files = [directory / f"{today - timedelta(days=i)}.json" for i in range(29, -1, -1)]
        files = [path for path in files if path.is_file()]
        if not files:
            warnings.append(f"{source}近30天本地新闻文件缺失")
        elif files[-1].stem < today.isoformat():
            warnings.append(f"{source}本地新闻最新文件：{files[-1].stem}")
        for path in reversed(files):
            try:
                matches = indexed[path] if indexed is not None and path in indexed else _news_matches(path, kws, 10000 if priority else 1800)
            except (OSError, ValueError):
                warnings.append(f"新闻文件无法读取：{folder}/{path.name}")
                continue
            for title, body, item_id in matches:
                identity = (title, body) if priority else signature(body or title)
                if identity in seen:
                    continue
                seen.add(identity)
                out.append({"date": path.stem, "publisher": source, "title": title, "text": body,
                            "local_file": str(path.relative_to(dataset)), "item_id": item_id})
    out.sort(key=lambda item: item["date"], reverse=True)
    if priority and len(out) > limit:
        out.sort(key=lambda item: not priority(item["title"] + "\n" + item["text"]))
    return out[:limit]


@lru_cache(maxsize=128)
def _risk_file(path, mtime, size):
    try:
        rows = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return ()
    result = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        text = str(row.get('title') or '') + '\n' + str(row.get('content') or row.get('summary') or row.get('brief') or '')
        if RISK.search(text) and (candidate(text) or SIGNAL.search(text)):
            result.append((str(row.get('id') or row.get('code') or ''), str(row.get('title') or ''), text))
    return tuple(result)


def location(dataset):
    return Path(dataset) / "built_data/event_text/news_index.sqlite"


def stamp(path):
    stat = path.stat()
    return f"{stat.st_mtime_ns}:{stat.st_size}"


@lru_cache(None)
def version():
    from AshareData.datautils import risk_signals
    from AshareData.datautils.dataloaders import market_values
    return "|".join(stamp(Path(p)) for p in (__file__, risk_signals.__file__, market_values.__file__))


def files(dataset, today):
    for folder in FOLDERS:
        for i in range(30):
            path = Path(dataset) / "scrap_data" / folder / f"{today-timedelta(days=i)}.json"
            if path.is_file():
                yield path


def lookup(dataset, today, words, risk=False):
    words = tuple(dict.fromkeys(w for w in words if w))
    path = location(dataset)
    if not words or not path.exists():
        return None
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True, timeout=.2)) as db:
            db.execute("BEGIN")
            if not all(db.execute("SELECT 1 FROM words WHERE word=?", (w,)).fetchone() for w in words):
                return None
            stamps = dict(db.execute("SELECT file,stamp FROM sources"))
            current = list(files(dataset, today))
            result = {p: [] for p in current}
            by_key = {p.parent.name + "/" + p.name: p for p in current}
            if any(stamps.get(k) != stamp(p) + version() for k, p in by_key.items()):
                return None
            hits = {}
            for word in words:
                for key, seq, title, body, ident in db.execute(
                    "SELECT file,seq,title,body,ident FROM hits WHERE word=? AND risk=?", (word, int(risk))
                ):
                    if key in by_key:
                        hits[key, seq] = (title, body, ident)
            for (key, seq), row in sorted(hits.items()):
                result[by_key[key]].append(row)
            return result
    except (sqlite3.Error, OSError):
        return None


def build(dataset, today, words, predict=classify):
    path = location(dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefixes = defaultdict(list)
    for word in words:
        prefixes[word[:2]].append(word)
    def matches(text):
        for prefix in {text[i:i+2] for i in range(len(text)-1)}:
            for word in prefixes.get(prefix, ()):
                if word in text:
                    yield word
    count = 0
    with closing(sqlite3.connect(path)) as db:
        db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS sources(file TEXT PRIMARY KEY,stamp TEXT);
            CREATE TABLE IF NOT EXISTS words(word TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS hits(word TEXT,risk INT,file TEXT,seq INT,title TEXT,body TEXT,ident TEXT);
            CREATE INDEX IF NOT EXISTS by_word ON hits(word,risk);
            CREATE INDEX IF NOT EXISTS by_file ON hits(file);
        """)
        if set(words) != {r[0] for r in db.execute("SELECT word FROM words")}:
            with db:
                db.execute("DELETE FROM sources")
                db.execute("DELETE FROM hits")
                db.execute("DELETE FROM words")
                db.executemany("INSERT INTO words VALUES (?)", ((w,) for w in words))
        for p in files(dataset, today):
            key = p.parent.name + "/" + p.name
            token = stamp(p) + version()
            if db.execute("SELECT 1 FROM sources WHERE file=? AND stamp=?", (key, token)).fetchone():
                continue
            stat = p.stat()
            args = stat.st_mtime_ns, stat.st_size
            rows, starts, corpus = _news_day(p, *args, 10000)
            hits, texts = [], []
            for i, row in enumerate(rows):
                end = starts[i+1]-1 if i+1 < len(rows) else len(corpus)
                found = list(matches(corpus[starts[i]:end]))
                hits.extend((w, 0, key, i, *row) for w in found)
                if found:
                    texts.append(dict(title=row[0], text=row[1]))
            for i, (ident, title, text) in enumerate(_risk_file(str(p), *args)):
                hits.extend((w, 1, key, i, title, text, ident) for w in matches(text))
            if texts:
                predict(texts, semantic=True)
            if stamp(p) + version() != token:
                raise RuntimeError(f"新闻文件正在更新 {p}")
            with db:
                db.execute("DELETE FROM hits WHERE file=?", (key,))
                db.executemany("INSERT INTO hits VALUES (?,?,?,?,?,?,?)", hits)
                db.execute("INSERT OR REPLACE INTO sources VALUES (?,?)", (key, token))
            count += 1
            print(key, len(texts), flush=True)
    return count


def warm_announcements(dataset, today):
    path = Path(dataset) / "scrap_data/sina_ann/history_20200101/ann.sqlite"
    if not path.exists():
        return
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        rows = db.execute("""SELECT title,body FROM base CROSS JOIN docs USING(id)
            WHERE day BETWEEN ? AND ? AND error='' AND chars>=100""",
            ((today-timedelta(days=7)).isoformat(), today.isoformat()))
        while batch := rows.fetchmany(256):
            texts = [dict(title=clean_text(title, 500), text=gzip.decompress(body).decode()[:3500])
                     for title, body in batch]
            classify(texts, semantic=True)


if __name__ == "__main__":
    from AshareData.utils.exchanges_utils.stock_utils import get_all_codes, stock_code_to_name
    codes = set(get_all_codes(bare=True))
    words = codes | {n for c in codes if (n := stock_code_to_name(c)) and len(n) >= 2}
    today = datetime.now(CN_TZ).date()
    print("更新新闻文件", build(DATASET, today, words), flush=True)
    warm_announcements(DATASET, today)
