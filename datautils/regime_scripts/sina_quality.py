"""Audit local Sina text against a date-stratified sample of CNINFO originals."""
from collections import Counter,defaultdict
from pathlib import Path
import csv,gzip,json,random,re,sqlite3,statistics,sys,time,unicodedata
import pymupdf
import requests

def normalized(text):
    return re.sub('[^a-z0-9一-鿿]','',unicodedata.normalize('NFKC',text).lower())

def grams(t):
    return Counter(t[i:i+6] for i in range(len(t)-5))

def category(t):
    for label,rx in [('风险','诉讼|仲裁|立案|处罚|留置|风险提示|业绩说明会|澄清|逾期|退市'),('法律','律师|法律意见'),('会议','股东会|董事会|股东大会'),('交易','交易|收购|重组|发行|减持|增持|回购|质押|担保')]:
        if re.search(rx,t):return label
    return '其他'

def audit(d,db):
    rng=random.Random(1216)
    group=defaultdict(list)
    risk=[]
    for row in db.execute("select id,day,base.title,pdf,kb from base join docs using(id) where error='' and kb<=4096 order by id"):
        group[row[1]].append(row)
        if category(row[2])=='风险':risk.append(row)
    selection=[r for day in sorted(group) for r in rng.sample(group[day],min(4,len(group[day])))]
    selection+=rng.sample(risk,min(24,len(risk)))
    # Deliberately test long documents and attachment-only pages separately.
    extra={}
    for label,condition in [('长文',"error='' and chars>30000"),('附件',"error='attachment'")]:
        candidates=db.execute(f"select id,day,base.title,pdf,kb from base join docs using(id) where {condition} and kb<=8192 order by id").fetchall()
        for row in rng.sample(candidates,min(24,len(candidates))):
            if row not in selection:
                extra[row[0]]=label
                selection.append(row)
    cache=d/'audit.jsonl'
    done={json.loads(line)['id'] for line in cache.read_text().splitlines()} if cache.exists() else set()
    session=requests.Session()
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    for aid,day,title,url,k in selection:
        if aid in done:continue
        start=time.monotonic()
        try:
            resp=session.get('https://static.cninfo.com.cn/'+url,timeout=(5,12),allow_redirects=False)
            if resp.status_code in (403,429):break
            resp.raise_for_status()
            with pymupdf.open(stream=resp.content,filetype='pdf') as pdf:
                txt=normalized(''.join(page.get_text() for page in pdf))
                pages=len(pdf)
            body=db.execute('select body from docs where id=?',(aid,)).fetchone()[0]
            sina=normalized(gzip.decompress(body).decode())
            x,y=grams(txt),grams(sina)
            shared=sum((x&y).values())
            record=dict(id=aid,day=day,stratum=extra.get(aid,"常规"),category=category(title),title=title,pages=pages,pdf_chars=len(txt),
                        sina_chars=len(sina),coverage=shared/max(1,sum(x.values())),precision=shared/max(1,sum(y.values())))
            with cache.open('a') as f:print(json.dumps(record,ensure_ascii=False),file=f)
            done.add(aid)
        except Exception as exc:print(aid,type(exc).__name__,flush=True)
        time.sleep(max(0,.5-(time.monotonic()-start)))

def report(d,db):
    cache=d/'audit.jsonl'
    quality={r['id']:r for r in map(json.loads,cache.read_text().splitlines())} if cache.exists() else {}
    agg=defaultdict(Counter)
    with (d/'sample.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['代码','日期','公告ID','标题','类型','状态','字符','传输字节','巨潮','新浪','PDF片段覆盖','新浪片段匹配'])
        for aid,code,day,title,k,url,p,err,n,b in db.execute('select id,code,day,base.title,kb,pdf,path,error,chars,bytes from base left join links using(id) left join docs using(id) order by day,code,id'):
            status=('待获取' if p else '未匹配') if err is None else err or '正文'
            cat=category(title)
            for key in ('合计',cat,day):
                agg[key][status]+=1
                agg[key]['total']+=1
                agg[key]['bytes']+=b or 0
                agg[key]['PDF_KiB']+=k
                if status!='正文':agg[key]['补缺_KiB']+=k
            q=quality.get(aid,{})
            w.writerow([code,day,aid,title,cat,status,n,b,'https://static.cninfo.com.cn/'+url,
                       'https://vip.stock.finance.sina.com.cn'+p if p else '',q.get('coverage',''),q.get('precision','')])
    print(agg['合计'])
    usable=[q for q in quality.values() if q['pdf_chars']>=100 and q.get('stratum')!='附件']
    if usable:
        print('pdf comparisons',len(usable),'median coverage',statistics.median(q['coverage'] for q in usable),'above 90%',sum(q['coverage']>=.9 for q in usable))
    (d/'summary.json').write_text(json.dumps(agg,ensure_ascii=False,indent=2))

if __name__=='__main__':
    d=Path(sys.argv[1])
    db=sqlite3.connect('file:'+str(d/'ann.sqlite')+'?mode=ro',uri=True)
    if '--audit' in sys.argv:audit(d,db)
    report(d,db)
