"""Incrementally encode local HTML announcements and both news feeds."""
import argparse
import bisect
import fcntl
import gzip
import hashlib
import json
import os
import sqlite3
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
from AshareData.datautils.dataloaders.text_emb import ROOT, DIM, STRIDE
from AshareData.datautils.dataloaders.feature_build.news_features import _cls_codes, _em_codes, _TZ_CN
from AshareData.paths import FIN_RETRIEVER_DIR
from AshareData.utils.exchanges_utils.a_open import get_trade_date_idx, get_trade_date_list
from AshareData.utils.exchanges_utils.stock_utils import get_code_idx

RAW = Path(__file__).resolve().parents[3] / 'dataset/scrap_data'
SINA = RAW / 'sina_ann/history_20200101/ann.sqlite'
dates = sorted(get_trade_date_list())
code_index = lru_cache(None)(get_code_idx)


def available(day, late):
    i = bisect.bisect_left(dates, day.replace('-', '') + ('Z' if late else ''))
    if i >= len(dates):
        raise ValueError(f'Extend trading calendar beyond {day}')
    return int(get_trade_date_idx(dates[i]))


def pool(v):
    x = v.mean(axis=0, dtype=np.float32)
    return (x / max(np.linalg.norm(x), 1e-10)).astype('<f2')


class Encoder:
    def __init__(self):
        import torch
        from sentence_transformers import SentenceTransformer
        torch.set_num_threads(4)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model = SentenceTransformer(FIN_RETRIEVER_DIR, device=device, local_files_only=True)
        if device == 'cuda':
            self.model.half()
        self.tok = self.model.tokenizer
        assert self.model.max_seq_length >= 402

    def encode(self, texts):
        import torch
        tokens = self.tok(texts, add_special_tokens=False, truncation=False,
                          return_attention_mask=False, verbose=False)['input_ids']
        chunks, ends = [], []
        for ids in tokens:
            chunks.extend([self.tok.cls_token_id, *ids[i:i+400], self.tok.sep_token_id]
                          for i in range(0, max(1, len(ids)), 400))
            ends.append(len(chunks))
        out = np.empty((len(chunks), DIM), dtype='<f2')
        order = np.argsort(list(map(len, chunks)))
        with torch.inference_mode():
            for i in range(0, len(order), 96):
                idx = order[i:i+96]
                batch = self.tok.pad({'input_ids': [chunks[j] for j in idx]},
                                     return_tensors='pt', verbose=False).to(self.model.device)
                x = self.model(dict(batch))['sentence_embedding']
                out[idx] = torch.nn.functional.normalize(x.float(), dim=1).cpu().numpy()
        if not np.isfinite(out).all():
            raise ValueError('nonfinite embedding')
        return [v if len(v)==1 else np.vstack([v, pool(v)])
                for v in np.split(out, ends[:-1])]


class Builder:
    def __init__(self, root=ROOT):
        root.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(root/'index.db', timeout=120)
        self.db.executescript('''
        pragma journal_mode=WAL;
        create table if not exists docs(id text primary key,hash blob,pos integer,n integer);
        create table if not exists links(id text,k integer,kind text,primary key(id,k));
        create index if not exists lookup on links(kind,k);
        create table if not exists daily(kind text,k integer,pos integer,n integer,primary key(kind,k));
        create table if not exists state(name text primary key,value integer);
        ''')
        self.path = root/'vectors.fp16'
        self.encoder = None

    def state(self, name):
        row = self.db.execute('select value from state where name=?', (name,)).fetchone()
        return row[0] if row else 0

    def save(self, name, value):
        with self.db:
            self.db.execute('insert or replace into state values(?,?)', (name, value))

    def build(self, rows):
        pending = {}
        for uid, day, codes, text in rows:
            if not text.strip():
                continue
            keys = sorted({day*100000+c for c in map(code_index, codes) if c >= 0})
            digest = hashlib.sha256((str(keys)+text).encode()).digest()
            if self.db.execute('select hash from docs where id=?', (uid,)).fetchone() != (digest,):
                pending[uid] = (keys, digest, text)
        if not pending:
            return 0
        if self.encoder is None:
            self.encoder = Encoder()
        vectors = self.encoder.encode([v[2] for v in pending.values()])
        # Serialize only the append and index update. Orphaned tails after crashes are safe.
        with self.db as db, self.path.open('a+b', buffering=0) as f:
            db.execute('begin immediate')
            f.seek(0, 2)
            f.truncate(f.tell() // STRIDE * STRIDE)
            f.seek(0, 2)
            affected = set()
            for (uid, (keys, digest, _)), v in zip(pending.items(), vectors):
                kind = 'ann' if uid.startswith('ann:') else 'news'
                affected.update(db.execute('select kind,k from links where id=?', (uid,)).fetchall())
                db.execute('delete from links where id=?', (uid,))
                db.execute('insert or replace into docs values(?,?,?,?)',
                           (uid, digest, f.tell()//STRIDE, len(v)))
                if f.write(v.tobytes()) != v.nbytes:
                    raise IOError('short write')
                db.executemany('insert into links values(?,?,?)', [(uid,k,kind) for k in keys])
                affected.update((kind,k) for k in keys)
            data = np.memmap(self.path, dtype='<f2', mode='r', shape=(f.tell()//STRIDE,DIM))
            for pair in affected:
                offsets = [p for p, in db.execute(
                    'select pos+n-1 from links join docs using(id) where kind=? and k=?', pair)]
                if not offsets:
                    db.execute('delete from daily where kind=? and k=?', pair)
                    continue
                pos = offsets[0]
                if len(offsets)>1:
                    pos = f.tell()//STRIDE
                    if f.write(pool(data[offsets]).tobytes()) != STRIDE:
                        raise IOError('short write')
                db.execute('insert or replace into daily values(?,?,?,?)', (*pair,pos,len(offsets)))
            os.fsync(f.fileno())
        return len(pending)


def news_rows(path, source):
    for item in json.loads(path.read_bytes()):
        if source == 'cls':
            ts = datetime.fromtimestamp(int(item['ctime']), tz=_TZ_CN)
            uid, codes = item['id'], _cls_codes(item)
            body = item.get('content') or item.get('brief')
        else:
            ts = datetime.fromisoformat(item['showTime'])
            uid, codes = item['code'], _em_codes(item)
            body = item.get('summary')
        text = ((item.get('title') or '')+' '+(body or '')).strip()
        yield f'{source}:{uid}', available(ts.date().isoformat(), ts.time().isoformat()>'15:00:00'), codes, text


def daily_announcements(b):
    src = sqlite3.connect(SINA, timeout=180)
    src.execute('create table if not exists daily_queue(id text primary key)')
    total = 0
    done = []
    while True:
        rows = src.execute("""select q.id,day,code,body from daily_queue q
            cross join base b on b.id=q.id cross join docs d on d.id=q.id
            where q.id>? and d.error='' order by q.id limit 64""",
            (done[-1][0] if done else '',)).fetchall()
        if not rows:
            break
        total += b.build((f'ann:{uid}', available(day, True), [code], gzip.decompress(body).decode())
                         for uid, day, code, body in rows)
        done.extend((r[0],) for r in rows)
    with src:
        src.executemany('delete from daily_queue where id=?', done)
    print('Daily announcements encoded', total)
    src.close()


def announcements(b, limit=None):
    src = sqlite3.connect(f'file:{SINA}?mode=ro', uri=True, timeout=90)
    name = 'history'
    cursor = b.state(name)
    end = src.execute('select max(rowid) from docs').fetchone()[0] or 0
    if limit:
        end = min(end, cursor + limit)
    while cursor < end:
        rows = src.execute("""select d.rowid,d.id,day,code,body from docs d
            cross join base b on b.id=d.id where d.rowid>? and d.rowid<=?
            and d.error='' order by d.rowid limit 64""", (cursor,end)).fetchall()
        if not rows:
            cursor = end
        else:
            n = b.build((f'ann:{uid}', available(day, True), [code], gzip.decompress(body).decode())
                        for _, uid, day, code, body in rows)
            cursor = rows[-1][0]
            print(time.ctime(), name, cursor, '/', end, 'encoded', n)
        b.save(name, cursor)
    src.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history', action='store_true')
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    b = Builder()
    lock = (ROOT / ('history.lock' if args.history else 'daily.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.history:
        announcements(b, limit=256)
    else:
        daily_announcements(b)
    for source in ('cls','em'):
        paths = sorted((RAW / ('news_cls' if source=='cls' else 'news_em724')).glob('????-??-??.json'), reverse=True)
        watermark = b.state(source+'_day')
        for path in paths:
            if not args.history and path not in paths[:14] and (
                    not watermark or int(path.stem.replace('-', '')) < watermark):
                continue
            stamp = path.stat().st_mtime_ns
            if b.state(str(path)) == stamp:
                continue
            rows = list(news_rows(path, source))
            count = sum(b.build(rows[i:i+512]) for i in range(0,len(rows),512))
            b.save(str(path), stamp)
            print(time.ctime(), source, path.stem, count)
        if paths and not args.history:
            b.save(source+'_day', int(paths[0].stem.replace('-', '')))
    while args.history:
        announcements(b)
        if not args.watch:
            break
        time.sleep(180)


if __name__ == '__main__':
    main()
