"""Public Chinese HuBERT only. Never read/write the monolithic downloader's .part file."""
from __future__ import annotations
import sys,os,shutil,time,hashlib,runpy,threading,uuid,random
from pathlib import Path
from urllib.request import Request,urlopen
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor,as_completed
HERE=Path(__file__).resolve().parent
CORE=HERE.parents[1]/'core'/'fetchssl8.py'
assert hashlib.sha256(CORE.read_bytes()).hexdigest()=='7627705b41cb2927e520cee0bdefb573b68794c292b80fa96766779604c0ad21'
PIN=runpy.run_path(str(CORE))
REV=PIN['REV']
REPO=PIN['REPO']
SIZE,SHA=PIN['FILES']['pytorch_model.bin']
BASE=Path(os.environ['LOCALAPPDATA'])/'Tailect/R08/chubert'
RANGES=BASE/'ranges'
HERECACHE=RANGES/'hubertverify'
DEST=HERECACHE/'pytorch_model.bin'
OTHER=BASE/'pytorch_model.bin'
BLOCK=1<<22
OFFSETS=range(0,SIZE,BLOCK)
lock=threading.Lock()
stop=threading.Event()
logfile=None
end=0
opened=time.monotonic()
def log(*args):
    msg=' '.join(map(str,(*args,round(time.monotonic()-opened,1),'s')))
    with lock:
        print(msg,flush=True)
        if logfile:
            print(msg,file=logfile,flush=True)

def size(p):
    return p.stat().st_size if p.exists() else 0
def ok(p):
    return PIN['check'](p)
def check_finish():
    if stop.is_set():
        return True
    if time.time()>=end or (HERECACHE/'STOP').is_file():
        stop.set()
        return True
    if ok(OTHER):
        log('[OTHER PINNED]',SIZE,SHA)
        stop.set()
        return True
    return False

def work(b):
    return HERECACHE/('incomplete_'+str(b))
def target(b):
    return RANGES/str(b)
def expected(b):
    return min(BLOCK,SIZE-b)
def missing(b):
    f=target(b)
    if f.exists():
        assert size(f)==expected(b)
        return False
    return True
def publish(a,b):
    try:
        os.link(a,b)
    except FileExistsError:
        assert size(a)==size(b) and hashlib.sha256(a.read_bytes()).digest()==hashlib.sha256(b.read_bytes()).digest()
def transfer(b):
    p=work(b)
    assert not p.is_symlink() and b in OFFSETS
    n=expected(b)
    base=size(p)
    assert base<=n
    sources=[('huggingface.co',''),('huggingface.co','?download=true'),('huggingface.co',''),('hf-mirror.com','')]
    failures=0
    mode=0
    while missing(b) and not check_finish():
        seen=size(p)
        if seen==n:
            publish(p,target(b))
            log('[RANGE READY]',b,n)
            return
        assert seen<n
        lo=b+seen
        hi=b+n-1
        host,suffix=sources[mode]
        url='https://'+host+'/'+REPO+'/resolve/'+REV+'/pytorch_model.bin'+suffix
        headers={'User-Agent':'HuBERT-reproducer/1.0','Range':f'bytes={lo}-{hi}','Accept-Encoding':'identity'}
        began=time.monotonic()
        try:
            with urlopen(Request(url,headers=headers),timeout=12) as r:
                if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {lo}-{hi}/{SIZE}':
                    raise ValueError('bad range')
                if r.headers.get('Content-Encoding','identity')!='identity':
                    raise ValueError('encoded')
                if r.headers.get('Content-Length') and int(r.headers['Content-Length'])!=hi-lo+1:
                    raise ValueError('size')
                first=r.read1(min(65536,n-seen))
                if not first:
                    raise EOFError
                with p.open('ab' if seen else 'xb',buffering=0) as out:
                    assert out.tell()==seen
                    out.write(first)
                    while out.tell()<n and not check_finish():
                        elapsed=time.monotonic()-began
                        if elapsed>75 or elapsed>14 and out.tell()-seen < 65536*elapsed:
                            break
                        item=r.read1(min(131072,n-out.tell()))
                        if not item:
                            raise EOFError
                        out.write(item)
                    out.flush()
                    os.fsync(out.fileno())
            if size(p)<n:
                log('[PARTIAL]',b,size(p),host,mode)
                mode=(mode+1)%len(sources)
            else:
                log('[SOURCE]',b,mode,round(time.monotonic()-began,1))
        except Exception as exc:
            log('[INTERRUPTED]',b,size(p),host,mode,type(exc).__name__,getattr(exc,'code','-'))
            if size(p)==seen:
                failures+=1
                mode=(mode+1)%len(sources)
                stop.wait(min(30,failures)+random.random())
            else:
                failures=0
                mode=(mode+1)%len(sources)
        if size(p)>seen:
            failures=0
    return

def assemble():
    if ok(OTHER):
        return OTHER
    if DEST.exists():
        assert ok(DEST)
        return DEST
    tmp=HERECACHE/('assembly_'+uuid.uuid4().hex)
    with tmp.open('xb') as out:
        for b in OFFSETS:
            assert not missing(b)
            with target(b).open('rb') as src:
                shutil.copyfileobj(src,out,1<<20)
        out.flush()
        os.fsync(out.fileno())
    with tmp.open('rb') as stream:
        h=hashlib.file_digest(stream,'sha256').hexdigest()
    log('[ASSEMBLED]',size(tmp),h)
    assert size(tmp)==SIZE and h==SHA
    publish(tmp,DEST)
    assert ok(DEST)
    return DEST

def run(threads=3,hours=12.0):
    global logfile,end
    assert 2<=threads<=4 and 0<hours<=24
    HERECACHE.mkdir(exist_ok=True,parents=True)
    assert shutil.disk_usage(HERECACHE).free>2<<30
    logfile=(HERE/('download_'+time.strftime('%Y%m%d_%H%M%S')+'.log')).open('x',encoding='utf8')
    end=time.time()+hours*3600
    absent=[b for b in OFFSETS if missing(b)]
    log('[START]',REPO,REV,'ready',len(OFFSETS)-len(absent),'remaining',len(absent),'threads',threads)
    try:
        if ok(DEST) or ok(OTHER):
            log('[PINNED] cache',SHA)
            return
        with ThreadPoolExecutor(threads) as ex:
            futures=[ex.submit(transfer,b) for b in absent]
            try:
                for job in as_completed(futures):
                    job.result()
            except BaseException:
                stop.set()
                raise
        if ok(OTHER):
            log('[PINNED] other',SHA)
            return
        if all(not missing(b) for b in OFFSETS):
            f=assemble()
            log('[PINNED] assembled',f.name,size(f),SHA)
        else:
            raise TimeoutError('Interrupted, rerun to resume')
    finally:
        logfile.close()
if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else 3,float(sys.argv[2]) if len(sys.argv)>2 else 12.0)
