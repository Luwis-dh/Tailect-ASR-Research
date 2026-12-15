"""R07. Local-only comparison, persistent enrollment, read-only historical reports."""
from __future__ import annotations
import argparse, base64, datetime, difflib, hashlib, json, os, re, secrets
import http.client
from array import array
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import subprocess, sys, tempfile, threading, time, wave, webbrowser
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
AD = PROJECT / '09_运行状态与恢复/ad.ps1'
HOST = 'autodl-container-d9d74196c3-fc583f1c'
BASE = '/root/autodl-tmp/tt_asr_R01'
LOCAL = Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'Tailect'
ARCHIVE = LOCAL / 'R07'
MAX_BYTES, MAX_SEC = 256*1024*1024, 1800
REF_BYTES = 16*1024*1024
PORT=6027
STATE=ARCHIVE/'local.json'
REPORT = re.compile(r'[0-9]{8}_[0-9]{6}_[a-f0-9]{12}')
PROTECTED = re.compile('[非不没无未别否勿莫零一二三四五六七八九十百千万亿两0123456789]')
NO_WIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
def sha(x): return hashlib.sha256(x).hexdigest()
def emit_json(obj):return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def js(obj):return emit_json(obj).replace('<',r'\u003c').replace('>',r'\u003e')
def dump(p,obj):p.write_text(emit_json(obj),encoding='utf-8')
def nameonly(s):return re.sub(r'[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]','',s.replace('\\','/').split('/')[-1])[:160] or '录音'
def peaks(src):
    """Local and offline reports share the same waveform envelope."""
    with wave.open(str(src)) as w:
        n=(w.getnframes()+459)//460
        y=[]
        while b:=w.readframes(max(1,n)):
            samples=array('h',b)[::max(1,n//1024)]
            y.append(max(abs(min(samples)),abs(max(samples))))
        return y

def decode(src,dest,info=None,reference=False):
    """Standard downmix. Recover channel-selective speech if a stereo mix cancels."""
    limit = 10 if reference else MAX_SEC
    args=['ffmpeg','-hide_banner','-loglevel','error','-xerror','-nostdin','-n',
          '-protocol_whitelist','file','-format_whitelist',
          'wav,flac,ogg,mp3,aac,amr,asf,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,aiff',
          '-i',str(src),'-map','0:a:0','-map_metadata','-1','-t',str(limit+1),
          '-ar','16000']
    def ff(target,options):
        try:p=subprocess.run(args+options+['-c:a','pcm_s16le',str(target)],capture_output=True,timeout=300,creationflags=NO_WIN)
        except FileNotFoundError:raise ValueError('本机找不到 FFmpeg，请检查安装和 PATH。')
        if p.returncode:raise ValueError('无法解码。请换用完整的 WAV、FLAC、MP3、M4A 等录音。')
    ff(dest,['-ac','1'])
    with wave.open(str(dest)) as f:
        if (f.getframerate(),f.getnchannels(),f.getsampwidth())!=(16000,1,2):raise ValueError('转换结果格式有误。')
        n=f.getnframes()/16000
    if reference and not .2<=n<=10:raise ValueError('请选择 0.2 至 10 秒的单条词语录音。')
    if not 0<n<=MAX_SEC:raise ValueError('仅接收非空、总时长不超过 30 分钟的录音。')
    # Mono files need no second pass. Preserve both model inputs identically.
    cmd=['ffprobe','-v','error','-select_streams','a:0','-show_entries','stream=channels','-of','csv=p=0']+args[7:13]
    try:r=subprocess.run(cmd,capture_output=True,timeout=45,creationflags=NO_WIN)
    except (FileNotFoundError,subprocess.TimeoutExpired):r=None
    if r and r.returncode==0 and r.stdout.strip()==b'2':
        with tempfile.TemporaryDirectory(dir=dest.parent) as scratch:
            raw=Path(scratch)/'check.wav'
            ff(raw,['-ac','2'])
            left=right=mix=0
            with wave.open(str(raw)) as f:
                while b:=f.readframes(16000):
                    z=array('h',b);step=max(1,int(n/2))*2
                    for l,h in zip(z[::step],z[1::step]):
                        left+=l*l;right+=h*h;mix+=(l+h)**2
            if mix<.12**2*4*max(left,right):
                ch=int(right>left)
                better=Path(scratch)/'selected.wav'
                ff(better,['-af','pan=mono|c0=c'+str(ch)])
                with wave.open(str(better)) as w:n=w.getnframes()/16000
                if not 0<n<=limit or reference and n<.2:raise ValueError('单声道转换后时长异常。')
                better.replace(dest)
                if info is not None:info['channel']=ch+1
    return n

class UserError(Exception):pass

def ad(*args,stage=None):
    """Keep private transport diagnostics, audio and credentials off both console and API."""
    cmd=['pwsh','-NoProfile','-NonInteractive','-File',str(AD),*args]
    timeout=7200 if stage else 60
    try:
        p=subprocess.Popen(cmd,cwd=PROJECT,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL,creationflags=NO_WIN)
    except OSError:raise UserError('未能调用项目连接器。请确认已安装 PowerShell 7。')
    timer=threading.Timer(timeout,p.kill);timer.daemon=True;timer.start()
    out=[];size=0;reason=''
    try:
        for line in p.stdout:
            size+=len(line)
            if size>32*1024*1024:
                p.kill();raise UserError('收到的结果超出限制，未采用。')
            if line.strip()==b'R07STAGE gpu' and stage:stage('gpu')
            if line.strip()==b'R07STAGE verify' and stage:stage('verify')
            if re.fullmatch(rb'R07FAIL [a-z]+',line.strip()):reason=line.split()[-1].decode()
            out.append(line)
        p.wait(timeout=15)
    finally:
        timer.cancel()
        if p.poll() is None:p.kill()
        p.stdout.close()
    if p.returncode:
        msg={'identity':'实例或工作目录已变更','upload':'音频传输或校验失败','gpu':'远端推理未完成，请核对模型部署和显存',
             'query':'词语登记未完成，请检查录音是否清晰',
             'result':'结果文件无效','request':'无法创建临时目录'}.get(reason,'连接中断或超时，请检查实例状态与项目连接')
        raise UserError(msg+'。如已传输，请核查启动窗口中的本次临时目录。')
    return b''.join(out)

def exchange(wav,stage,bank=None,word=''):
    if (bank is None)==(not word):raise ValueError('请求类型无效。')
    stage('identity')
    if ad('run','hostname && pwd').strip().splitlines()!=[HOST.encode(),BASE.encode()]:
        raise UserError('实例或工作目录与绑定不符，未发送录音。')
    private='R07/io/compare_'+secrets.token_hex(16)
    print('本次临时目录',private,flush=True)
    module='register7' if word else 'review7'
    begin=f"""set -eo pipefail
umask 077
stage=identity
trap 'echo R07FAIL $stage' ERR
test "$(hostname)" = "{HOST}"
test "$(pwd)" = "{BASE}"
source env.sh
test -f R07/{module}.py
stage=request
d={private}
mkdir -p R07/io
mkdir -- "$d"
clean_request() {{
    unlink "$d/input.wav" 2>/dev/null || :
    unlink "$d/bank.json" 2>/dev/null || :
    unlink "$d/output.json" 2>/dev/null || :
    rmdir -- "$d" || echo R07UNCLEAN
}}
trap clean_request EXIT
stage=upload
"""
    arg=" '"+base64.b64encode(word.encode()).decode()+"'" if word else ' "$d/bank.json"'
    end=f"""stage={'query' if word else 'gpu'}
echo R07STAGE gpu
python -B R07/{module}.py "$d/input.wav" "$d/output.json"{arg} </dev/null >/dev/null || test "$?" = 2
stage=result
echo R07STAGE verify
test -s "$d/output.json"
echo "R07RESULT $(sha256sum "$d/output.json" | cut -c1-64)"
base64 -w 0 "$d/output.json"
echo
echo R07DONE
"""
    stage('transfer')
    with tempfile.TemporaryDirectory(prefix='r07-bridge-') as tmp:
        script=Path(tmp)/'run.sh'
        with script.open('wb') as f:
            f.write(begin.encode('ascii'))
            for path,filename in [(wav,'input.wav'),(bank,'bank.json')]:
                if not path:continue
                digest=hashlib.sha256()
                f.write(f"base64 -d > \"$d/{filename}\" <<'END_R07_AUDIO'\n".encode('ascii'))
                with path.open('rb') as src:
                    while chunk:=src.read(49152):
                        digest.update(chunk)
                        f.write(base64.b64encode(chunk)+b'\n')
                f.write(f"END_R07_AUDIO\necho '{digest.hexdigest()}  {private}/{filename}' | sha256sum -c - >/dev/null\n".encode('ascii'))
            f.write(end.encode('ascii'))
        reply=ad('script',script.as_posix(),stage=stage)
    warning='远端清理未完成，请核查启动窗口中的本次临时目录。' if b'R07UNCLEAN' in reply else ''
    if warning: print(warning,private,flush=True)
    m=re.search(rb'^R07RESULT ([0-9a-f]{64})\r?\n([a-zA-Z0-9+/=]+)\r?\nR07DONE\r?$',reply,re.M)
    if not m:raise UserError('未收到完整识别结果，请保留原录音后重试。')
    raw=base64.b64decode(m[2],validate=True)
    if sha(raw)!=m[1].decode():raise UserError('收到的结果指纹不符，未采用。')
    return raw,warning

def diff(a,b):
    # Logical risk is unknown. Only highlight surface changes in numbers/negation.
    def clean(t):
        return ''.join(ch.lower() for ch in re.sub(r'\[[^\]]{0,30}\]','',t) if ch.isalnum())
    if a==b:return dict(pieces=[],kind='same')
    x,y=clean(a),clean(b)
    warn=PROTECTED.findall(x)!=PROTECTED.findall(y)
    kind='critical' if warn else 'change' if x!=y else 'format'
    op=difflib.SequenceMatcher(a=a,b=b,autojunk=False).get_opcodes() if len(a)+len(b)<3000 else [('replace',0,len(a),0,len(b))]
    return dict(kind=kind,pieces=[[a[i:j],b[u:v],int(t!='equal')] for t,i,j,u,v in op])

def report(meta,raw):
    if sha(raw)!=meta['result_sha256']:raise UserError('结果指纹变化，无法复核。')
    result=json.loads(raw)
    complete=result['complete'];parts=result['segments']
    if type(complete)!=bool or not isinstance(parts,list) or not parts or len(parts)>5000:
        raise UserError('没有可供比对的句段。')
    end=0;rows=[]
    for s in parts:
        a,b,old,new=s['start'],s['end'],s['old_hyp'],s['hyp']
        if not (0<=a<b<=meta['duration']+.1 and a>=end-.1 and isinstance(new,str) and isinstance(old,str)):
            raise UserError('时间或文本格式异常，未采用。')
        if a>end+.12:complete=False
        end=b
        rows.append(dict(start=a,end=b,old_hyp=old,hyp=new,
                         old_status=s.get('old_status','ok'),status=s.get('status','ok'),**diff(old,new)))
    if end<meta['duration']-.12:complete=False
    timing={k:result.get(k) for k in ('elapsed','peak_mib','old_sec','new_sec','old_calls','new_calls','old_decodes','new_decodes','review_count')}
    bank=meta['bank']
    known=set(bank['factory_words'])|{r['word'] for r in bank['entries']}
    hits=result.get('hits')
    if not isinstance(hits,list) or len(hits)>10000:raise UserError('自动找词结果缺失或异常。')
    found=[]
    for h in hits:
        if (not isinstance(h,dict) or not isinstance(h.get('word'),str) or h['word'] not in known or
            type(h.get('used'))!=bool or any(type(h.get(k)) not in (int,float) for k in ('start','end','score')) or
            not 0<=h['score']<=1 or not 0<=h['start']<h['end']<=meta['duration']+.1):
            raise UserError('自动找词结果与本次词库或音频不符。')
        found.append(dict(word=h['word'],start=h['start'],end=h['end'],score=h['score'],
                          used=h['used'],reason=str(h.get('reason') or '')[:200]))
    return dict(meta=meta,rows=rows,hits=found,complete=complete,version=str(result.get('version','R07')),**timing)

def template(info):
    return (HERE/'index.html').read_text('utf-8').replace('/*INIT*/',js(info))

def save(folder,entry):
    dump(folder/'record.json',entry['meta'])
    page=template(dict(offline=entry))
    (folder/'回听.html').write_text(page,'utf-8')


FACTORY=json.loads((HERE/'factory.json').read_bytes())
if len(set(FACTORY))!=64:raise ValueError('出厂词表不完整。')
WORD=re.compile('[一-鿿A-Za-z0-9]{1,8}')
MODES=('mixed','factory','personal')
MAX_WORDS=128
DEMOS={
    ('R07','Summer.wav'):'暑假工与水果工近音',
    ('R07','Address.wav'):'奶奶，称呼句',
    ('R07','Carry.wav'):'奶奶，带孙子',
    ('R07','Family.wav'):'父母称呼，查是否错插奶奶',
    ('R05','72081.wav'):'“毛头”还是“帽子”',
    ('R06','Hat2.wav'):'教官的帽子',
    ('R06','Neighbor.wav'):'邻居姐姐',
    ('R06','Sister2.wav'):'说到姐姐的另一段话',
    ('R06','B02.wav'):'爷爷的名字',
    ('R05','C14.wav'):'零钱句，检查是否误听“帽子”',
    ('R05','M040.wav'):'赚钱与零钱近音',
    ('R06','B10.wav'):'青麻糍',
}
REFERENCES={('R06','Sister.wav'):'姐姐',('R06','Hat.wav'):'帽子',('R06','Finger.wav'):'手指',
            ('R06','Grandfather.wav'):'爷爷',('R07','Grandmother.wav'):'奶奶'}

def atomic_config(p,obj):
    pending=p.with_suffix('.'+secrets.token_hex(8)+'.new')
    try:
        dump(pending,obj)
        pending.replace(p)
    finally:pending.unlink(missing_ok=True)

class Library:
    """Archive entries are immutable. One atomic index selects the current versions."""
    def __init__(self,archive):
        self.root=archive/'词库'
        self.root.mkdir(parents=True,exist_ok=True)
        self.state=self.root/'词库.json'
        self.lock=threading.RLock()
        if not self.state.exists():
            atomic_config(self.state,dict(mode='mixed',rev=0,enabled=[],disabled=[],records=[]))
    def read(self):
        with self.lock:
            s=json.loads(self.state.read_bytes())
            if (s.get('mode') not in MODES or type(s['rev'])!=int or not set(s['disabled'])<=set(FACTORY)
                    or len(set(s['enabled']))>MAX_WORDS):
                raise UserError('本机词库设置损坏，请还原词库备份。')
            rows={r['id']:r for r in s['records']}
            if any(not REPORT.fullmatch(r['id']) or not WORD.fullmatch(r['word']) for r in rows.values()):
                raise UserError('本机词库目录无效。')
            if not set(s['enabled'])<=rows.keys() or len({rows[k]['word'] for k in s['enabled']})!=len(s['enabled']):
                raise UserError('有词条缺失或同一词启用了多个版本，请还原备份。')
            return s
    def public(self):
        return dict(self.read(),factory=FACTORY,max_entries=MAX_WORDS)
    def snapshot(self,s):
        enabled=set(s['enabled']) if s['mode']!='factory' else set()
        entries=[{k:r[k] for k in ('id','word','entry_sha256')} for r in s['records'] if r['id'] in enabled]
        disabled=set(s['disabled']) if s['mode']=='mixed' else set()
        replaced={r['word'] for r in entries}
        factory=[] if s['mode']=='personal' else [w for w in FACTORY if w not in disabled|replaced]
        return dict(mode=s['mode'],rev=s['rev'],factory_words=factory,entries=entries)
    def payload(self,s):
        snap=self.snapshot(s)
        entries=[]
        for row in snap['entries']:
            b=self.checked(row,'entry')
            e=json.loads(b)
            if e['word']!=row['word']:raise UserError('个人词条和索引不符，请恢复该版本。')
            entries.append(e)
        if not snap['factory_words'] and not entries:raise UserError('当前词库为空。请先启用至少一个词，或恢复出厂词库。')
        # Exclude any disabled words that now have a user-defined replacement.
        disabled=[w for w in s['disabled'] if w not in {e['word'] for e in entries}] if s['mode']=='mixed' else []
        return snap,dict(factory=s['mode']!='personal',disabled=disabled,entries=entries)
    def checked(self,row,key):
        d=self.root/row['id']
        p=d/('entry.json' if key=='entry' else 'audio.wav')
        if d.resolve().parent!=self.root.resolve() or p.is_symlink() or not p.is_file():
            raise UserError('词条文件失效。可停用该版本后再试。')
        b=p.read_bytes()
        if sha(b)!=row[key+'_sha256']:raise UserError('词条文件指纹变化，已停止读取。请还原备份。')
        return b
    def listen(self,ident):
        row=next((r for r in self.read()['records'] if r['id']==ident),None)
        if not row:raise UserError('未找到这一版示范录音。')
        return self.checked(row,'audio')
    def select(self,s,ident,on):
        row=next((r for r in s['records'] if r['id']==ident),None)
        if not row:raise UserError('词条不存在。')
        if on:
            ids={r['id'] for r in s['records'] if r['word']==row['word']}
            s['enabled']=[k for k in s['enabled'] if k not in ids]+[ident]
            if len(s['enabled'])>MAX_WORDS:raise UserError('个人词库最多启用 128 个词，请先停用部分词条。')
        else:s['enabled']=[k for k in s['enabled'] if k!=ident]
    def change(self,data):
        with self.lock:
            s=self.read()
            if data.get('rev')!=s['rev']:raise UserError('词库已更新，请刷新后再试。')
            op=data.get('op')
            if op=='mode' and data.get('value') in MODES:s['mode']=data['value']
            elif op=='select' and type(data.get('on'))==bool:self.select(s,data.get('id'),data['on'])
            elif op=='factory' and data.get('word') in FACTORY and type(data.get('on'))==bool:
                w=data['word']
                s['disabled']=[x for x in s['disabled'] if x!=w]+([] if data['on'] else [w])
            elif op=='reset':s.update(mode='factory',disabled=[])
            else:raise UserError('未知操作。')
            s['rev']+=1
            atomic_config(self.state,s)
            return self.public()
    def register(self,folder,word,note,duration,raw):
        if len(raw)>512*1024:raise UserError('词条参数过大，未保存。')
        result=json.loads(raw)
        if result.get('rejected'):raise UserError('登记未通过。'+str(result['rejected'])[:200])
        e=result.get('entry')
        if not isinstance(e,dict) or e.get('word')!=word:raise UserError('登记结果与所教词语不符，未保存。')
        dest=folder/'entry.json'
        dump(dest,e)
        row=dict(id=folder.name,word=word,note=note,created=datetime.datetime.now().isoformat(timespec='seconds'),
                 duration=duration,entry_sha256=sha(dest.read_bytes()),audio_sha256=sha((folder/'audio.wav').read_bytes()))
        dump(folder/'meta.json',row)
        with self.lock:
            s=self.read()
            s['records'].insert(0,row)
            self.select(s,folder.name,True)
            if s['mode']=='factory':s['mode']='mixed'
            s['rev']+=1
            folder.rename(self.root/folder.name)
            atomic_config(self.state,s)
        return row

def process(folder,name,update,remote,library,word='',note=''):
    start=time.monotonic()
    update('convert')
    src=folder/'source.bin'
    dest=folder/'audio.wav'
    conversion={}
    seconds=decode(src,dest,conversion,reference=bool(word))
    src.unlink()
    if word:
        raw,warning=remote(dest,update,word=word)
        update('save')
        library.register(folder,word,note,seconds,raw)
        return warning
    snapshot,bank=library.payload(library.read())
    path=folder/'bank.json'
    dump(path,bank)
    try:raw,warning=remote(dest,update,bank=path)
    finally:path.unlink(missing_ok=True)
    update('save')
    info=dict(name=name,run=folder.name,duration=seconds,peaks=peaks(dest),bank=snapshot,**conversion,
              created=datetime.datetime.now().isoformat(timespec='seconds'),audio_sha256=sha(dest.read_bytes()),
              result_sha256=sha(raw),wall=round(time.monotonic()-start,2),warning=warning)
    entry=report(info,raw)
    info.update(hits=len(entry['hits']),used=sum(h['used'] for h in entry['hits']))
    (folder/'result.json').write_bytes(raw)
    save(folder,entry)
    return warning

class Desk:
    def __init__(self,archive,remote):
        self.archive=archive.resolve();self.remote=remote
        self.library=Library(archive)
        self.lock=threading.Lock();self.active=threading.Lock()
        self.session=secrets.token_hex(24)
        self.current=dict(phase='idle')
    def status(self):
        with self.lock:return {**self.current,'busy':self.active.locked()}
    def update(self,phase,**kw):
        with self.lock:self.current.update(phase=phase,**kw)
    def reset(self,ident,name,word):
        with self.lock:self.current=dict(id=ident,name=name,word=word,phase='receive',start=time.time())
    def worker(self,tmp,folder,name,word,note):
        try:
            warning=process(folder,name,self.update,self.remote,self.library,word,note)
            ident=folder.name
            if not word:folder.rename(self.archive/ident)
            self.update('done',warning=warning)
            print('已保存',ident,flush=True)
        except (ValueError,UserError) as e:
            self.update('error',message=str(e) if isinstance(e,UserError) or type(e) is ValueError else '结果解析失败。')
        except Exception as e:
            print('本次处理异常',type(e).__name__,flush=True)
            self.update('error',message='未能完成处理，请核对磁盘、原始音频和项目连接后重试。')
        finally:
            try:tmp.cleanup()
            finally:self.active.release()
    def summary(self):
        items=[]
        for p in sorted(self.archive.iterdir(),reverse=True):
            if not REPORT.fullmatch(p.name) or not p.is_dir() or p.is_symlink():continue
            try:
                meta=json.loads((p/'record.json').read_bytes())
                if meta.get('run')==p.name:
                    bank=meta['bank']
                    fields={k:meta[k] for k in ('name','duration','run','created','hits','used')}
                    fields.update(mode=bank['mode'],factory_count=len(bank['factory_words']),private_count=len(bank['entries']))
                    items.append(fields)
            except Exception:continue
        return items
    def demos(self):
        old=list(DEMOS)+list(REFERENCES)
        old.extend(('R06',f'{letter}{k:02d}.wav') for letter,count in [('B',12),('T',6)] for k in range(1,count+1))
        candidates=[self.archive.parent/year/'实测原声'/name for year,name in old]
        demos={}
        for p in candidates:
            try:
                if (p.is_file() and not p.is_symlink() and p.resolve().parent==p.parent
                        and p.stat().st_size<=12*1024*1024):demos[sha(str(p).encode())[:20]]=p
            except OSError:continue
        return demos

def make_server(port=PORT,archive=ARCHIVE,remote=exchange):
    archive.mkdir(parents=True,exist_ok=True)
    desk=Desk(archive,remote)
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def setup(self):
            super().setup();self.connection.settimeout(90)
        def send(self,code,payload,mime=None):
            data=payload if isinstance(payload,bytes) else emit_json(payload).encode()
            self.send_response(code)
            self.send_header('Content-Type',mime or 'application/json; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Frame-Options','DENY')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Referrer-Policy','no-referrer')
            self.send_header('Cross-Origin-Resource-Policy','same-origin')
            self.send_header('Content-Security-Policy',"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src blob: 'self'; connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            self.send_header('Content-Length',str(len(data)));self.end_headers()
            self.wfile.write(data)
        def allow(self,public=False):
            if self.headers.get('Host')!=self.server.localhost:return False
            if self.headers.get('Origin','http://'+self.server.localhost)!='http://'+self.server.localhost:return False
            if not public and self.headers.get('X-Session')!=desk.session:return False
            return True
        def err(self,status,message):self.send(status,dict(error=message))
        def do_GET(self):
            try:self.get()
            except (BrokenPipeError,TimeoutError,ConnectionError):pass
            except Exception:self.err(500,'无法加载本机记录。请检查文件是否完整。')
        def get(self):
            if self.path=='/alive' and self.allow(True) and self.headers.get('X-Control')==desk.control:
                return self.send(200,dict(app='Tailect / R07',busy=desk.active.locked()))
            if not self.allow(self.path=='/'):return self.err(403,'仅限本机页面，服务重启后请刷新。')
            if self.path=='/':return self.send(200,template(dict(token=desk.session)).encode(),'text/html; charset=utf-8')
            if self.path=='/status':return self.send(200,desk.status())
            if self.path=='/index':
                demos=[dict(id=k,name=p.name,current=p.parent.parent==desk.archive,
                            scene=DEMOS.get((p.parent.parent.name,p.name)),
                            support=REFERENCES.get((p.parent.parent.name,p.name)))
                       for k,p in desk.demos().items()]
                return self.send(200,dict(history=desk.summary(),demos=demos,library=desk.library.public()))
            if self.path.startswith('/voice/') and REPORT.fullmatch(self.path[7:]):
                try:return self.send(200,desk.library.listen(self.path[7:]),'audio/wav')
                except UserError as exc:return self.err(409,str(exc))
            if self.path.startswith('/demo/'):
                path=desk.demos().get(self.path[6:])
                if path:return self.send(200,path.read_bytes(),'audio/wav')
            mode,_,ident=self.path[1:].partition('/')
            if mode in ('result','audio') and REPORT.fullmatch(ident):
                folder=desk.archive/ident
                if folder.resolve().parent!=desk.archive.resolve():return self.err(403,'无效目录。')
                meta=json.loads((folder/'record.json').read_bytes())
                if meta['run']!=ident: return self.err(409,'本机记录编号不一致。')
                if mode=='result':return self.send(200,report(meta,(folder/'result.json').read_bytes()))
                b=(folder/(mode+'.wav')).read_bytes()
                if sha(b)!=meta[mode+'_sha256']:return self.err(409,'音频指纹不一致。')
                return self.send(200,b,'audio/wav')
            self.err(404,'找不到该条记录。')
        def do_POST(self):
            if self.path=='/stop' and self.allow(True) and self.headers.get('X-Control')==desk.control:
                if not desk.active.acquire(False):return self.err(409,'仍在处理请求。')
                self.send(200,dict(stopped=True))
                threading.Thread(target=self.server.shutdown,daemon=True).start()
                return
            if self.path not in ('/run','/teach','/library') or not self.allow():
                return self.err(403,'请求已拒绝，请刷新启动页。')
            teaching=self.path=='/teach'
            config=self.path=='/library'
            try:n=int(self.headers.get('Content-Length','0'))
            except ValueError:return self.err(400,'文件长度异常。')
            if not 0<n<=(4096 if config else REF_BYTES if teaching else MAX_BYTES) or self.headers.get('Transfer-Encoding'):
                return self.err(413,'内容不得为空。对话上限 256 MiB，示范上限 16 MiB。')
            if not desk.active.acquire(False):return self.err(409,'已有任务进行中，请稍候。')
            if config:
                try:
                    data=json.loads(self.rfile.read(n))
                    if not isinstance(data,dict):raise ValueError()
                    return self.send(200,desk.library.change(data))
                except UserError as e:return self.err(409,str(e))
                except Exception:return self.err(400,'修改未完成，请确认设置与存储空间。')
                finally:desk.active.release()
            tmp=None
            try:
                state=desk.library.read()
                if str(state['rev'])!=self.headers.get('X-Library'):
                    raise UserError('词库已改变。请刷新页面，确认本次使用的词库。')
                word=unquote(self.headers.get('X-Word','')).strip() if teaching else ''
                if teaching:
                    if not WORD.fullmatch(word):raise UserError('请用 1 至 8 个汉字、字母或数字填写词语。')
                    active={r['word'] for r in state['records'] if r['id'] in state['enabled']}
                    if len(active|{word})>MAX_WORDS:raise UserError('个人词库最多启用 128 个词，请先停用部分词条。')
                elif self.headers.get('X-Word') or self.headers.get('X-Ref-Bytes'):
                    raise UserError('识别只接受对话原声。')
                else:
                    snap=desk.library.snapshot(state)
                    if not snap['factory_words'] and not snap['entries']:raise UserError('请至少启用一个词，或恢复出厂词库。')
                ident=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')+secrets.token_hex(6)
                name=nameonly(unquote(self.headers.get('X-Name','')))
                note=re.sub(r'[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]','',unquote(self.headers.get('X-Local-Note','')))[:100] if teaching else ''
                desk.reset(ident,name,word)
                tmp=tempfile.TemporaryDirectory(dir=desk.archive,prefix='incoming-')
                folder=Path(tmp.name)/ident;folder.mkdir()
                with (folder/'source.bin').open('xb') as f:
                    while n:
                        data=self.rfile.read(min(n,1024*1024))
                        if not data:raise ConnectionError()
                        f.write(data);n-=len(data)
                threading.Thread(target=desk.worker,args=(tmp,folder,name,word,note),daemon=False).start()
            except UserError as e:
                desk.active.release()
                if tmp:tmp.cleanup()
                return self.err(409,str(e))
            except Exception:
                desk.update('error',message='文件接收失败，请检查磁盘后重试。')
                desk.active.release()
                if tmp:tmp.cleanup()
                return self.err(400,'文件接收不完整。')
            self.send(202,dict(id=ident))
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    server.localhost='127.0.0.1:'+str(server.server_port)
    desk.control=server.control=secrets.token_hex(32)
    return server

def local_request(port,control,mode):
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=2)
    try:
        conn.request('POST' if mode=='stop' else 'GET','/'+mode,headers={'X-Control':control})
        response=conn.getresponse()
        return json.loads(response.read(1024)) if response.status==200 else {}
    finally:conn.close()

def existing():
    try:
        v=json.loads(STATE.read_bytes());port=v['port'];control=v['control']
        if not isinstance(port,int) or not 0<port<65536 or not re.fullmatch('[a-f0-9]{64}',control):return
        if local_request(port,control,'alive').get('app')=='Tailect / R07':return port,control
    except (OSError,ValueError,TypeError,KeyError,http.client.HTTPException):pass

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-open',action='store_true')
    parser.add_argument('--stop',action='store_true')
    parser.add_argument('--teach',action='store_true')
    args=parser.parse_args()
    suffix='#words' if args.teach else ''
    old=existing()
    if args.stop:
        if not old:print('没有检测到本机 R07 服务。')
        elif local_request(*old,'stop').get('stopped'):print('本机 R07 服务已停止。远端实例不受影响。')
        else:print('仍有任务运行，未停止。请等处理完成后重试。');sys.exit(1)
        sys.exit(0)
    if old:
        url='http://127.0.0.1:'+str(old[0])+'/'
        print('已在运行',url)
        if not args.no_open:webbrowser.open(url+suffix)
        sys.exit(0)
    try:service=make_server(PORT)
    except OSError:
        print('无法监听本机端口 6027。请确认端口空闲后重试。');sys.exit(1)
    url='http://'+service.localhost+'/'
    dump(STATE,dict(port=service.server_port,control=service.control))
    print('天台话听译对比  R07\n只在本机提供服务。请保留这个窗口。\n'+url,flush=True)
    if not args.no_open:webbrowser.open(url+suffix)
    try:service.serve_forever()
    except KeyboardInterrupt:print('服务退出。已发送的请求可能仍在完成。')
    finally:
        service.server_close()
        if STATE.exists() and json.loads(STATE.read_bytes()).get('control')==service.control:
            STATE.unlink()
