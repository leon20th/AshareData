"""Resume a text-only Sina backfill against the local CNINFO stock index."""
import argparse
import datetime
import fcntl
import json
import re
import sqlite3
import time
import sina_month as sina

ROOT = sina.ROOT / 'sina_ann'
DEST = ROOT / 'history_20200101'
SEED = ROOT / '2026111620261215' / 'ann.sqlite'


def load_index(db):
    end = datetime.date.today().isoformat()
    for p in sorted((sina.ROOT / 'cninfo/stock').glob('*.json')):
        if not re.fullmatch(r'\d{6}', p.stem):
            continue
        rows = []
        for a in json.loads(p.read_bytes()):
            url = a['adjunctUrl'] or ''
            day = url[10:20]
            if '2020-01-01' <= day <= end and url.lower().endswith('.pdf'):
                rows.append((a['announcementId'], p.stem, day, a['announcementTitle'],
                             a['adjunctSize'], url))
        with db:
            before = db.total_changes
            db.executemany('insert or ignore into base values(?,?,?,?,?,?)', rows)
            if db.total_changes > before:
                db.execute('delete from lists where code=?', (p.stem,))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--initial-rate", type=float, default=15)
    parser.add_argument("--resume-index", action="store_true", help="继续已建立的历史索引，不重扫巨潮文件")
    parser.add_argument("--start-offset", type=int, default=0, help="先续抓当前组，最后回查之前的失败项")
    args = parser.parse_args()
    sina.limiter = sina.AdaptiveRate(args.initial_rate)
    DEST.mkdir(exist_ok=True, parents=True)
    lock = (DEST / 'writer.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    target = DEST / 'ann.sqlite'
    if not target.exists():
        with sqlite3.connect(f'file:{SEED}?mode=ro', uri=True) as src:
            tmp = DEST / 'seed.tmp'
            dst = sqlite3.connect(tmp)
            src.backup(dst)
            dst.close()
            tmp.replace(target)
    db = sqlite3.connect(target, timeout=30)
    db.executescript('pragma journal_mode=WAL; pragma synchronous=NORMAL;'
                     'create index if not exists by_stock on base(code,day);')
    print(time.ctime(), 'HTML only, initial limit', sina.limiter.rate)
    if not args.resume_index:
        load_index(db)
    elif not db.execute("select 1 from base limit 1").fetchone():
        raise SystemExit("No historical index to resume")
    print('Indexed', db.execute('select count(*),min(day),max(day) from base').fetchone())
    codes = [x[0] for x in db.execute('select distinct code from base order by code')]
    offsets = list(range(0, len(codes), 16))
    if args.start_offset not in offsets:
        parser.error("start-offset must identify an existing 16-stock group")
    offsets.sort(key=lambda i: i < args.start_offset)
    for i in offsets:
        group = codes[i:i+16]
        print(time.ctime(), 'stock offset', i, '/', len(codes), group[0])
        jobs = []
        for code in group:
            if not db.execute("select 1 from lists where code=? and error=''", (code,)).fetchone():
                rows = db.execute('select id,day,title from base where code=?', (code,)).fetchall()
                jobs.append((code, rows))
        sina.run(db, 'lists', jobs, DEST)
        marks = ','.join('?' for _ in group)
        pending = db.execute(f"""select b.id,l.path from base b join links l using(id)
            left join docs d using(id) where b.code in ({marks})
            and (d.id is null or d.error not in ('','short','attachment'))""", group).fetchall()
        sina.run(db, 'docs', pending, DEST)
    print(time.ctime(), 'Pass complete', db.execute('select error,count(*) from docs group by error').fetchall())


if __name__ == '__main__':
    main()
