"""Refresh Sina HTML only, without changing the historical list checkpoints."""
import datetime
import fcntl
import json
import sqlite3
from sina_backfill import DEST, sina


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    guard = (DEST/'daily.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    db = sqlite3.connect(DEST/'ann.sqlite', timeout=180)
    db.executescript("""
    pragma journal_mode=WAL;
    create table if not exists base(id text primary key,code text,day text,title text,kb int,pdf text);
    create index if not exists by_stock on base(code,day);
    create table if not exists lists(code text primary key,bytes int,lat real,error text,n int);
    create table if not exists links(id text primary key,path text unique,title text);
    create table if not exists docs(id text primary key,bytes int,lat real,error text,chars int,body blob);
    create table if not exists daily_queue(id text primary key);
    create table if not exists refresh(day text);
    """)
    today = datetime.date.today()
    last = db.execute('select max(day) from refresh').fetchone()[0]
    start = ((datetime.date.fromisoformat(last) if last else today)-datetime.timedelta(days=7)).isoformat()
    records = []
    for p in (sina.ROOT/'cninfo/stock').glob('??????.json'):
        if not p.stem.isdigit():
            continue
        for item in json.loads(p.read_bytes()):
            url = item['adjunctUrl'] or ''
            day = url[10:20]
            if start <= day <= today.isoformat() and url.lower().endswith('.pdf'):
                records.append((item['announcementId'], p.stem, day,
                                item['announcementTitle'], item['adjunctSize'], url))
    if not records:
        raise RuntimeError(f'No CNINFO metadata since {start}')
    db.execute('create temp table recent(id text primary key)')
    db.executemany('insert or ignore into recent values(?)', [(r[0],) for r in records])
    with db:
        db.executemany('insert or ignore into base values(?,?,?,?,?,?)', records)
    jobs = {}
    for code, uid, day, title in db.execute("""select code,id,day,base.title from recent
            join base using(id) left join links using(id) where path is null"""):
        jobs.setdefault(code, []).append((uid, day, title))
    # Network waits and list checkpoints stay outside the shared database.
    tmp = sqlite3.connect(':memory:')
    tmp.executescript("""create table lists(code primary key,bytes,lat,error,n);
                         create table links(id primary key,path unique,title);
                         create table docs(id primary key,bytes,lat,error,chars,body);""")
    print('Sina HTML', start, len(records), 'records, stocks to match', len(jobs))
    sina.run(tmp, 'lists', list(jobs.items()), DEST)
    with db:
        db.executemany('insert or ignore into links values(?,?,?)', tmp.execute('select * from links'))
    pending = db.execute("""select id,path from recent join links using(id) left join docs using(id)
                            where error is null or error not in ('','attachment','short')""").fetchall()
    for i in range(0, len(pending), 500):
        sina.run(tmp, 'docs', pending[i:i+500], DEST)
        with db:
            for row in tmp.execute('select * from docs'):
                db.execute("delete from docs where id=? and error!=''", (row[0],))
                db.execute('insert or ignore into docs values(?,?,?,?,?,?)', row)
        tmp.execute('delete from docs')
    with db:
        db.execute("""insert or ignore into daily_queue select id from recent join docs using(id)
                      where error=''""")
        db.execute('insert into refresh values(?)', (today.isoformat(),))
    print('Queued', db.execute('select count(*) from daily_queue').fetchone()[0])


if __name__ == '__main__':
    main()
