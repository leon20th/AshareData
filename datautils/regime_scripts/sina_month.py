"""Sina announcement corpus, resume by rerunning with the same date range."""
import argparse, concurrent.futures as cf, fcntl, gzip, html, json, random, re, sqlite3
import threading,time,unicodedata,statistics
from pathlib import Path
from urllib.parse import parse_qs,urlsplit
import requests
from lxml import html as dom

ROOT=Path(__file__).resolve().parents[2]/'dataset/scrap_data'
HOST='https://vip.stock.finance.sina.com.cn'
tls=threading.local()
lock=threading.Lock()
next_at=0
pause=threading.Event()
class AdaptiveRate:
    """Evaluate completed HTTP requests at batch boundaries, including listing pages."""
    def __init__(self, initial=15):
        self.rate = min(15., max(2., float(initial)))
        self.stable = 0
        self.requests = self.errors = 0

    def record(self, error):
        with lock:
            self.requests += 1
            self.errors += bool(error)

    def finish_batch(self, healthy=True):
        # The executor has joined, so there are no concurrent fetches here.
        n, failures = self.requests, self.errors
        self.requests = self.errors = 0
        previous = self.rate
        if n and failures > .03*n:
            self.rate = max(2., previous*.75)
            self.stable = 0
        elif not healthy or failures > .005*n:
            self.stable = 0
        elif self.rate < 15:
            self.stable += n
            if self.stable >= 500:
                self.rate = min(15., previous+1)
                self.stable = 0
        return dict(requests=n, request_errors=failures, limit=previous,
                    next_limit=self.rate, stable_requests=self.stable)


limiter = AdaptiveRate()


def fetch(path):
    result = _fetch(path)
    if result[3] != 'paused':
        limiter.record(result[3])
    return result


def _fetch(path):
    global next_at
    if not re.fullmatch(r'/corp/(?:go.php/vCB_AllBulletin/stockid/\d{6}\.phtml|view/vCB_AllBulletin(?:Detail)?\.php\?[a-zA-Z0-9_=&]+)',path):
        raise ValueError('Non-HTML announcement route')
    if not hasattr(tls,'s'):
        tls.s=requests.Session()
        tls.s.headers['Accept-Encoding']='gzip'
    with lock:
        time.sleep(max(0,next_at-time.monotonic()))
        next_at=time.monotonic()+1/limiter.rate
    if pause.is_set():return '',0,0,'paused'
    start=time.monotonic()
    try:
        with tls.s.get(HOST+path,timeout=(5,15),stream=True,allow_redirects=False) as r:
            if r.status_code in (403,429):
                pause.set()
            if r.status_code!=200:return '',0,time.monotonic()-start,str(r.status_code)
            if 'pdf' in r.headers.get('Content-Type','').lower():
                return '',0,time.monotonic()-start,'unexpected-pdf'
            b=r.raw.read()
            body=gzip.decompress(b) if b.startswith(b'\x1f\x8b') else b
            t=body.decode('gb18030','replace')
            return t,len(b),time.monotonic()-start,''
    except Exception as e:return '',0,time.monotonic()-start,type(e).__name__

def norm(t):
    t=unicodedata.normalize('NFKC',html.unescape(t))
    return re.sub(r'[^\w]|_','',re.sub(r'^(?:\d{6}:)?[^:]{1,10}:','',t)).lower()

def listing(job):
    code,rows=job
    items=[];size=elapsed=0;err=''
    first=min(a[1] for a in rows)
    for page in range(1,501):
        path=('/corp/go.php/vCB_AllBulletin/stockid/'+code+'.phtml' if page==1 else
              f'/corp/view/vCB_AllBulletin.php?stockid={code}&Page={page}')
        t,b,dt,err=fetch(path)
        size+=b;elapsed+=dt
        if err:break
        found=re.findall(r"""(\d{4}-\d\d-\d\d)&nbsp;<a [^>]*href=['"](/corp/view/vCB_AllBulletinDetail.php[^'"]+)['"]>(.*?)</a>""",t)
        if not found:
            err='empty-list';break
        items.extend(found)
        if min(x[0] for x in found)<first or '下一页' not in t:break
    else:
        err='page-limit'
    by_day={}
    for dd,path,tt in items:
        by_day.setdefault(dd,[]).append((dd,path,tt))
    pairs=[]
    for aid,day,title in rows:
        items=by_day.get(day,[])
        nt=norm(title)
        opts={html.unescape(path):tt for dd,path,tt in items if dd==day and norm(tt)==nt}
        if not opts and len(nt)>=8:
            opts={html.unescape(path):tt for dd,path,tt in items if dd==day and len(norm(tt))>=8 and (norm(tt).endswith(nt) or nt.endswith(norm(tt)))}
        if not opts:
            # Some issuers include their full registered name only on CNINFO.
            bare=re.sub(r'^.{2,34}?股份有限公司','',nt)
            if len(bare)>=2:
                opts={html.unescape(path):tt for dd,path,tt in items if dd==day and norm(tt)==bare}
        if len(opts)==1:
            p,tt=next(iter(opts.items()))
            if parse_qs(urlsplit(p).query).get('stockid')==[code]:pairs.append((aid,p,tt))
    return (code,size,elapsed,err,len(items)),pairs

def detail(job):
    aid,path=job
    t,b,dt,err=fetch(path)
    x=''
    if not err:
        try:
            tag=dom.fromstring(t).get_element_by_id('content')
            x='\n'.join(t.strip() for t in tag.itertext() if t.strip())
        except (KeyError,ValueError,dom.etree.ParserError):
            err='parse'
        if not x:err='empty'
        elif len(x)<100:err='attachment' if '附件' in x else 'short'
    return (aid,b,dt,err,len(x),gzip.compress(x.encode(),compresslevel=3,mtime=0)),[]

def run(db,kind,jobs,d):
    rng=random.Random(20261216);rng.shuffle(jobs)
    start=time.monotonic();pos=0
    for workers,n in [(1,30),(2,50),(4,80),(8,120)]+[(8,300)]*((len(jobs)+299)//300):
        batch=jobs[pos:pos+n]
        if not batch:break
        before=time.monotonic();dur=[];errors=0;size=0
        with cf.ThreadPoolExecutor(workers) as pool:
            for row,pairs in pool.map(listing if kind=='lists' else detail,batch):
                if row[3]=='paused':continue
                dur.append(row[2]);size+=row[1]
                errors+=row[3] not in ('','attachment','short')
                db.execute('insert or replace into '+kind+' values('+','.join('?'*len(row))+')',row)
                if pairs:db.executemany('insert or ignore into links values(?,?,?)',pairs)
                if len(dur)%20==0:db.commit()
        db.commit()
        pos+=len(batch)
        sec=time.monotonic()-before
        stat=dict(stage=kind,workers=workers,batch=len(dur),done=pos,total=len(jobs),errors=errors,
                  seconds=round(sec,2),rate=round(len(dur)/sec,3),p95=round(sorted(dur)[int(.95*len(dur))],3),
                  bytes=size,elapsed=round(time.monotonic()-start,2),stamp=time.strftime('%FT%T'))
        stopped = pause.is_set() or errors > len(dur)*.2
        stat.update(limiter.finish_batch(not stopped and errors <= len(dur)*.03))
        print(json.dumps(stat),flush=True)
        with (d/'speed.jsonl').open('a') as f:print(json.dumps(stat),file=f)
        if stopped:raise SystemExit('service unavailable; stopped')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--start',default='2026-11-16')
    parser.add_argument('--end',default='2026-12-15')
    parser.add_argument('--rematch',action='store_true',help='Retry companies with unmatched announcements')
    args=parser.parse_args()
    d=ROOT/'sina_ann'/(args.start+'-'+args.end).replace('-','')
    d.mkdir(parents=True,exist_ok=True)
    guard=(d/'writer.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    db=sqlite3.connect(d/'ann.sqlite',timeout=30)
    db.executescript('''
    pragma journal_mode=WAL;
    create table if not exists base(id text primary key,code text,day text,title text,kb int,pdf text);
    create table if not exists lists(code text primary key,bytes int,lat real,error text,n int);
    create table if not exists links(id text primary key,path text unique,title text);
    create table if not exists docs(id text primary key,bytes int,lat real,error text,chars int,body blob);
    ''')
    if not db.execute('select 1 from base limit 1').fetchone():
        for p in (ROOT/'cninfo/stock').glob('*.json'):
            for a in json.loads(p.read_bytes()):
                u=a['adjunctUrl'] or ''
                if args.start<=u[10:20]<=args.end and u.lower().endswith('.pdf'):
                    db.execute('insert or ignore into base values(?,?,?,?,?,?)',(a['announcementId'],p.stem,u[10:20],a['announcementTitle'],a['adjunctSize'],u))
        db.commit()
    stocks={}
    condition="code not in (select code from lists where error='')"
    if args.rematch:
        condition+=" or code in (select code from base left join links using(id) where path is null)"
    for code,aid,day,title in db.execute("select code,id,day,title from base where "+condition):
        stocks.setdefault(code,[]).append((aid,day,title))
    run(db,'lists',list(stocks.items()),d)
    run(db,'docs',db.execute("select id,path from links where id not in (select id from docs where error in ('','attachment','short'))").fetchall(),d)
    db.close()
if __name__=='__main__':main()
