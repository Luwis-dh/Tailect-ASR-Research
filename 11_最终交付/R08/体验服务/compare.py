"""R08 local listening desk. V5.1, R07 and R08 receive the same normalized WAV.

This service is loopback-only. It uses the preconfigured project transport and
the three-argument R08 CLI. Enrollment records and result files are immutable.
Explicit user reviews live alongside each report and are never sent to inference.
"""
from __future__ import annotations
import argparse, base64, datetime, difflib, hashlib, json, os, re, secrets
import collections, http.client, math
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
ARCHIVE = LOCAL / 'R08'
MAX_BYTES, MAX_SEC = 256*1024*1024, 1800
REF_BYTES = 16*1024*1024
PORT=6028
STATE=ARCHIVE/'local.json'
REPORT = re.compile(r'[0-9]{8}_[0-9]{6}_[a-f0-9]{12}')
PROTECTED = re.compile('[非不没无未别否勿莫零一二三四五六七八九十百千万亿两0123456789]')
NO_WIN = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
MAX_WAITING = 3
HEX = re.compile('[0-9a-f]{64}')
SAMPLE_NAME = re.compile(r'[a-zA-Z0-9一-鿿_-]{1,80}\.wav')
STAGE_SECS = 7200
VOTES = ('','V5.1 更准','R07 更准','R08 更准','三版意思都对','三版都不对','听不清')
RATINGS = {
    'vote':VOTES,
    'person':('','原声复放','同人重说','换人','身份不明'),
    'scene':('','孤词','新句','自然对话','熟悉的句子','来源不明'),
    'heard':('','说了这个词','同义另一说法','近音异义','没说这个词','听不清'),
    'meaning':('','意思正确','漏掉','误添','意思有误','无法判断'),
}
NOTE_FIELDS = {'word':8,'edit':1000,'dialect':160}
def sha(x): return hashlib.sha256(x).hexdigest()
def emit_json(obj):return json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def js(obj):return emit_json(obj).replace('<',r'\u003c').replace('>',r'\u003e')
def dump(p,obj):p.write_text(emit_json(obj),encoding='utf-8')
def nameonly(s):return re.sub(r'[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]','',s.replace('\\','/').split('/')[-1])[:160] or '录音'
def pcm_sha(wav):
    """Ignore WAV metadata when linking repeated submissions of the same audio."""
    h=hashlib.sha256()
    with wave.open(str(wav)) as reader:
        assert reader.getparams()[:3] == (1,2,16000)
        while buf:=reader.readframes(65536): h.update(buf)
    return h.hexdigest()

def local_file(directory,name):
    p=directory/name
    if p.is_symlink() or not p.is_file() or p.resolve().parent!=directory.absolute():
        raise UserError('本机文件失效或位置已更改，请先核对档案。')
    return p

def finite(x):return type(x) in (int,float) and math.isfinite(x)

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
    timeout=STAGE_SECS if stage else 60
    try:
        p=subprocess.Popen(cmd,cwd=PROJECT,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                           stderr=subprocess.DEVNULL,creationflags=NO_WIN)
    except OSError:raise UserError('未能调用项目连接器。请确认已安装 PowerShell 7。')
    def interrupt():
        if p.poll() is not None:return
        # On Windows the child SSH process may also hold the stdout pipe open.
        if os.name=='nt':
            try:
                subprocess.run(['taskkill.exe','/PID',str(p.pid),'/T','/F'],
                               capture_output=True,timeout=10,creationflags=NO_WIN)
            except (OSError,subprocess.TimeoutExpired):pass
        if p.poll() is None:p.kill()
    timer=threading.Timer(timeout,interrupt);timer.daemon=True;timer.start()
    out=[];size=0;reason=''
    try:
        for line in p.stdout:
            size+=len(line)
            if size>32*1024*1024:
                interrupt();raise UserError('收到的结果超出限制，未采用。')
            if line.strip()==b'R08STAGE gpu' and stage:stage('gpu')
            if line.strip()==b'R08STAGE verify' and stage:stage('verify')
            if re.fullmatch(rb'R08FAIL [a-z]+',line.strip()):reason=line.split()[-1].decode()
            out.append(line)
        p.wait(timeout=15)
    finally:
        timer.cancel()
        if p.poll() is None:interrupt()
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
    private='R08/io/compare_'+secrets.token_hex(16)
    print('本次临时目录',private,flush=True)
    module='register8' if word else 'compare8'
    begin=f"""set -eo pipefail
umask 077
stage=identity
trap 'echo R08FAIL $stage' ERR
test "$(hostname)" = "{HOST}"
test "$(pwd)" = "{BASE}"
source env.sh
test -f R08/{module}.py
stage=request
d={private}
mkdir -p R08/io
mkdir -- "$d"
clean_request() {{
    unlink "$d/input.wav" 2>/dev/null || :
    unlink "$d/bank.json" 2>/dev/null || :
    unlink "$d/output.json" 2>/dev/null || :
    rmdir -- "$d" || echo R08UNCLEAN
}}
trap clean_request EXIT
stage=upload
"""
    arg=" '"+base64.b64encode(word.encode()).decode()+"'" if word else ' "$d/bank.json"'
    end=f"""stage={'query' if word else 'gpu'}
echo R08STAGE gpu
python -B R08/{module}.py "$d/input.wav" "$d/output.json"{arg} </dev/null >/dev/null || test "$?" = 2
stage=result
echo R08STAGE verify
test -s "$d/output.json"
echo "R08RESULT $(sha256sum "$d/output.json" | cut -c1-64)"
base64 -w 0 "$d/output.json"
echo
echo R08DONE
"""
    stage('transfer')
    with tempfile.TemporaryDirectory(dir=wav.parent,prefix='r08-bridge-') as tmp:
        script=Path(tmp)/'run.sh'
        with script.open('wb') as f:
            f.write(begin.encode('ascii'))
            for path,filename in [(wav,'input.wav'),(bank,'bank.json')]:
                if not path:continue
                digest=hashlib.sha256()
                f.write(f"base64 -d > \"$d/{filename}\" <<'END_R08_AUDIO'\n".encode('ascii'))
                with path.open('rb') as src:
                    while chunk:=src.read(49152):
                        digest.update(chunk)
                        f.write(base64.b64encode(chunk)+b'\n')
                f.write(f"END_R08_AUDIO\necho '{digest.hexdigest()}  {private}/{filename}' | sha256sum -c - >/dev/null\n".encode('ascii'))
            f.write(end.encode('ascii'))
        reply=ad('script',script.as_posix(),stage=stage)
    warning='远端清理未完成，请核查启动窗口中的本次临时目录。' if b'R08UNCLEAN' in reply else ''
    if warning: print(warning,private,flush=True)
    m=re.search(rb'^R08RESULT ([0-9a-f]{64})\r?\n([a-zA-Z0-9+/=]+)\r?\nR08DONE\r?$',reply,re.M)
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
    # The portable model response and downloadable report contain no local
    # enrollment text. Only the private archive can supply that information.
    if 'local_glosses' in meta:meta={k:v for k,v in meta.items() if k!='local_glosses'}
    if sha(raw)!=meta['result_sha256']:raise UserError('结果指纹变化，无法复核。')
    result=json.loads(raw)
    # A historical report may predate release tagging. Never fill those gaps
    # from the currently deployed model or from any mutable local files.
    release=result.get('release')
    policy=result.get('policy_sha256')
    if release is not None and (not isinstance(release,str) or not re.fullmatch(r'[ -~]{1,256}',release)):
        raise UserError('模型发布标识格式异常，未采用。')
    if policy is not None and (not isinstance(policy,str) or not re.fullmatch('[0-9a-fA-F]{64}',policy)):
        raise UserError('模型策略指纹格式异常，未采用。')
    policy=policy.lower() if policy else None
    if meta.get('release',release)!=release or meta.get('policy_sha256',policy)!=policy:
        raise UserError('档案与原始结果的模型标识不一致，请核对本机文件。')
    complete=result['complete'];parts=result['segments']
    if type(complete)!=bool or not isinstance(parts,list) or not parts or len(parts)>5000:
        raise UserError('没有可供比对的句段。')
    end=0;rows=[]
    for s in parts:
        a,b,old,seven,new=s['start'],s['end'],s['old_hyp'],s['r07_hyp'],s['hyp']
        if not (finite(a) and finite(b) and 0<=a<b<=meta['duration']+.1 and a>=end-.1
                and all(isinstance(t,str) for t in (old,seven,new))):
            raise UserError('时间或文本格式异常，未采用。')
        if a>end+.12:complete=False
        end=b
        v5=diff(old,new);v7=diff(seven,new)
        kind=max((v5['kind'],v7['kind']),key=('same','format','change','critical').index)
        rows.append(dict(start=a,end=b,old_hyp=old,r07_hyp=seven,hyp=new,kind=kind,
                         old_status=s.get('old_status','ok'),r07_status=s.get('r07_status','ok'),
                         status=s.get('status','ok'),v5=v5,v7=v7))
    if end<meta['duration']-.12:complete=False
    fields=['elapsed','peak_mib','review_count','r07_review_count']
    fields.extend(key+'_'+unit for key in ('old','r07','new') for unit in ('sec','calls','decodes'))
    timing={k:result[k] for k in fields if finite(result.get(k))}
    bank=meta['bank']
    known=set(bank['factory_words'])|{r['word'] for r in bank['entries']}
    def extract(key):
        hits=result.get(key)
        if not isinstance(hits,list) or len(hits)>50000:raise UserError('自动找词结果缺失或异常。')
        found=[]
        for h in hits:
            if (not isinstance(h,dict) or not isinstance(h.get('word'),str) or h['word'] not in known or
                type(h.get('used'))!=bool or any(not finite(h.get(k)) for k in ('start','end','score')) or
                not 0<=h['score']<=1 or not 0<=h['start']<h['end']<=meta['duration']+.1):
                raise UserError('自动找词结果与本次词库或音频不符。')
            data={k:str(h.get(k) or '')[:500] for k in ('state','reason','source','alternative')}
            found.append(dict(word=h['word'],start=h['start'],end=h['end'],score=h['score'],used=h['used'],**data))
        return found
    return dict(meta=meta,rows=rows,hits=extract('hits'),r07_hits=extract('r07_hits'),
                complete=complete,version=str(result.get('version','R08')),
                release=release,policy_sha256=policy,**timing)

def template(info):
    info=dict(info,choices=RATINGS,limits=NOTE_FIELDS,maxWaiting=MAX_WAITING)
    return ((HERE/'index.html').read_text('utf-8')
            .replace('/*THEME*/',(HERE/'studio.css').read_text('utf-8'))
            .replace('/*SCRIPT*/',(HERE/'studio.js').read_text('utf-8'))
            .replace('/*INIT*/',js(info)))

def gloss_digest(meta,items):
    # Detect accidental edits or a snapshot copied from another report.
    data=[meta['run'],meta['audio_sha256'],meta['result_sha256'],items]
    return sha(json.dumps(data,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())

def gloss_targets(entry):
    words={h['word'] for key in ('hits','r07_hits') for h in entry[key]}
    return {r['id']:r for r in entry['meta']['bank']['entries'] if r['word'] in words}

def valid_gloss(note):
    return (isinstance(note,str) and 0<len(note)<=100 and bool(note.strip())
            and not re.search(r'[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069\ud800-\udfff]',note))

def checked_glosses(meta,entry):
    if 'local_glosses' not in meta:return {}
    problem=UserError('本机登记释义与当时的词条或报告不符，已隐藏释义。')
    packet=meta['local_glosses']
    if not isinstance(packet,dict) or packet.get('format')!=1:raise problem
    items=packet.get('items')
    if not isinstance(items,dict) or not 0<len(items)<=MAX_WORDS:raise problem
    eligible=gloss_targets(entry)
    for ident,item in items.items():
        r=eligible.get(ident)
        if (not r or not REPORT.fullmatch(ident) or not isinstance(item,dict) or
            set(item)!={'word','entry_sha256','note'} or item['word']!=r['word'] or
            item['entry_sha256']!=r['entry_sha256'] or not valid_gloss(item['note'])):raise problem
    if packet.get('sha256')!=gloss_digest(meta,items):raise problem
    return {ident:item['note'] for ident,item in items.items()}

def save(folder,entry,records=()):
    meta=dict(entry['meta'])
    meta.pop('local_glosses',None)
    eligible=gloss_targets(entry) if records else {}
    items={}
    for r in records:
        source=eligible.get(r['id'])
        if (source and valid_gloss(r.get('note')) and r['word']==source['word']
                and r['entry_sha256']==source['entry_sha256']):
            items[r['id']]={k:r[k] for k in ('word','entry_sha256','note')}
    display=dict(entry,meta=meta)
    display.pop('gloss_ids',None)
    bundle=dict(offline=display)
    if items:
        meta=dict(meta,local_glosses=dict(format=1,items=items,sha256=gloss_digest(meta,items)))
        # This second namespace never enters the model result or notes export.
        bundle['glossary']=checked_glosses(meta,display)
        display['gloss_ids']=list(items)
    dump(folder/'record.json',meta)
    page=template(bundle)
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
        self.root=archive.resolve()/'词库'
        self.root.mkdir(parents=True,exist_ok=True)
        if self.root!=self.root.resolve():raise UserError('词库目录不能是链接。')
        self.state=self.root/'词库.json'
        if self.state.is_symlink():raise UserError('请用原始词库文件。')
        self.lock=threading.RLock()
        if not self.state.exists():
            atomic_config(self.state,dict(mode='mixed',rev=0,enabled=[],disabled=[],records=[]))
    def read(self):
        with self.lock:
            s=json.loads(local_file(self.root,'词库.json').read_bytes())
            if (s.get('mode') not in MODES or type(s['rev'])!=int or not set(s['disabled'])<=set(FACTORY)
                    or len(set(s['enabled']))>MAX_WORDS):
                raise UserError('本机词库设置损坏，请还原词库备份。')
            rows={r['id']:r for r in s['records']}
            if (len(rows)!=len(s['records']) or any(not REPORT.fullmatch(r['id']) or not WORD.fullmatch(r['word'])
                    or not all(HEX.fullmatch(r[k]) for k in ('audio_sha256','entry_sha256','pcm_sha256'))
                    for r in rows.values())):
                raise UserError('本机词库目录无效。')
            if not set(s['enabled'])<=rows.keys() or len({rows[k]['word'] for k in s['enabled']})!=len(s['enabled']):
                raise UserError('有词条缺失或同一词启用了多个版本，请还原备份。')
            return s
    def public(self):
        return dict(self.read(),factory=FACTORY,max_entries=MAX_WORDS)
    def snapshot(self,s):
        enabled=set(s['enabled']) if s['mode']!='factory' else set()
        entries=[{k:r[k] for k in ('id','word','entry_sha256','pcm_sha256','parent_pcm')} for r in s['records'] if r['id'] in enabled]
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
        if d.resolve()!=d or p.is_symlink() or not p.is_file():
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
    def register(self,folder,word,note,duration,raw,parent_pcm=''):
        if len(raw)>512*1024:raise UserError('词条参数过大，未保存。')
        result=json.loads(raw)
        if result.get('rejected'):raise UserError('登记未通过。'+str(result['rejected'])[:200])
        e=result.get('entry')
        if not isinstance(e,dict) or e.get('word')!=word:raise UserError('登记结果与所教词语不符，未保存。')
        dest=folder/'entry.json'
        dump(dest,e)
        row=dict(id=folder.name,word=word,note=note,created=datetime.datetime.now().isoformat(timespec='seconds'),
                 pcm_sha256=pcm_sha(folder/'audio.wav'),parent_pcm=parent_pcm,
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

def process(folder,name,update,remote,library,word='',note='',clip='',queue_sec=0):
    start=time.monotonic()
    update('convert')
    src=folder/'source.bin'
    dest=folder/'audio.wav'
    conversion={}
    seconds=decode(src,dest,conversion,reference=bool(word))
    src.unlink()
    if word:
        parent_pcm=parent_of_capture(library.root.parent,clip,dest)
        raw,warning=remote(dest,update,word=word)
        update('save')
        library.register(folder,word,note,seconds,raw,parent_pcm)
        return warning
    state=library.read()
    snapshot,bank=library.payload(state)
    path=folder/'bank.json'
    dump(path,bank)
    try:raw,warning=remote(dest,update,bank=path)
    finally:path.unlink(missing_ok=True)
    update('save')
    info=dict(name=name,run=folder.name,duration=seconds,peaks=peaks(dest),bank=snapshot,**conversion,
              pcm_sha256=pcm_sha(dest),queue_sec=round(queue_sec,2),
              created=datetime.datetime.now().isoformat(timespec='seconds'),audio_sha256=sha(dest.read_bytes()),
              result_sha256=sha(raw),wall=round(time.monotonic()-start,2),warning=warning)
    entry=report(info,raw)
    info.update(release=entry['release'],policy_sha256=entry['policy_sha256'])
    info.update(hits=len(entry['hits']),used=sum(h['used'] for h in entry['hits']),
                complete=entry['complete'],r07_hits=len(entry['r07_hits']),
                r07_used=sum(h['used'] for h in entry['r07_hits']))
    (folder/'result.json').write_bytes(raw)
    # The per-request bank was already removed. Only matched personal
    # versions can contribute a private local definition after inference.
    save(folder,entry,state['records'])
    return warning

def parent_of_capture(archive,header,wav):
    if not header:return ''
    ident,first,last=header.split('/')
    first,last=int(first),int(last)
    if not REPORT.fullmatch(ident) or not 3200<=last-first<=160000 or first<0:
        raise UserError('选取的片段无效。')
    folder=archive/ident
    src=local_file(folder,'audio.wav')
    record=json.loads(local_file(folder,'record.json').read_bytes())
    if sha(src.read_bytes())!=record['audio_sha256']:
        raise UserError('片段所在原声校验未通过。')
    with wave.open(str(src)) as f:
        if last>f.getnframes():raise UserError('片段超出原声时长。')
        f.setpos(first)
        if sha(f.readframes(last-first))!=pcm_sha(wav):
            raise UserError('截取的片段与原声不一致。')
    return record['pcm_sha256']

class Desk:
    """At most one transmission at a time. A waiting job has never left this PC.

    Library membership cannot change between acceptance and recognition. A new
    enrollment therefore runs alone. Each request gets an isolated local folder.
    """
    def __init__(self,archive,remote):
        self.archive=archive.resolve()
        self.remote=remote
        self.library=Library(archive)
        self.lock=threading.RLock()
        self.review_lock=threading.Lock()
        self.session=secrets.token_hex(24)
        self.control=secrets.token_hex(32)
        self.pending=collections.deque()
        self.recent=collections.deque(maxlen=20)
        self.current=self.receiving=None
        self.stopping=False
        self.worker_thread=None

    def busy(self):
        with self.lock:return bool(self.pending or self.current or self.receiving)

    def status(self):
        with self.lock:
            active=self.current or self.receiving or {'phase':'idle'}
            return dict(**active,busy=self.busy(),receiving=self.receiving,
                        queued=[dict(q[0]) for q in self.pending],recent=list(self.recent))

    def reserve(self,name,word,rev):
        with self.lock:
            if self.receiving or self.stopping:raise UserError('刚有新录音传入，请稍后再试。')
            if self.busy() and (word or (self.current or {}).get('word') or any(q[0]['word'] for q in self.pending)):
                raise UserError('登记需要独占词库，请等当前任务完成。')
            if len(self.pending)>=MAX_WAITING:raise UserError('本机等待队列已满，请稍后再试。')
            state=self.library.read()
            if rev!=str(state['rev']):raise UserError('词库已改变，请刷新后确认本次所用词库。')
            if word:
                if not WORD.fullmatch(word):raise UserError('请用 1 至 8 个汉字、字母或数字填写词语。')
                active={r['word'] for r in state['records'] if r['id'] in state['enabled']}
                if len(active|{word})>MAX_WORDS:raise UserError('个人词库最多启用 128 个词，请先停用部分词条。')
            else:
                snap=self.library.snapshot(state)
                if not snap['factory_words'] and not snap['entries']:
                    raise UserError('请至少启用一个词，或恢复出厂词库。')
            ident=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')+secrets.token_hex(6)
            self.receiving=dict(id=ident,name=name,word=word,phase='receive',start=time.time(),rev=state['rev'])
            return ident

    def release(self,ident):
        with self.lock:
            if self.receiving and self.receiving['id']==ident:self.receiving=None

    def enqueue(self,tmp,folder,note,clip):
        with self.lock:
            assert self.receiving['id']==folder.name
            job=dict(self.receiving,phase='queue')
            self.receiving=None
            self.pending.append((job,tmp,folder,note,clip))
            if not self.worker_thread:
                self.worker_thread=threading.Thread(target=self.drain,daemon=False)
                self.worker_thread.start()

    def cancel(self,ident):
        with self.lock:
            item=next((it for it in self.pending if it[0]['id']==ident),None)
            if not item:raise UserError('任务已开始或已结束，仅能取消还在本机排队的录音。')
            self.pending.remove(item)
            self.recent.appendleft(dict(item[0],phase='cancelled',finished=time.time()))
        item[1].cleanup()

    def update(self,phase):
        with self.lock:self.current=dict(self.current,phase=phase)

    def drain(self):
        while True:
            with self.lock:
                if not self.pending:
                    self.worker_thread=None
                    return
                job,tmp,folder,note,clip=self.pending.popleft()
                self.current=dict(job,phase='convert')
            try:
                if self.library.read()['rev']!=job['rev']:
                    raise UserError('词库在等待时被改动，任务已取消，请核对后重试。')
                warning=process(folder,job['name'],self.update,self.remote,self.library,
                                job['word'],note,clip,time.time()-job['start'])
                if not job['word']:folder.rename(self.archive/folder.name)
                final=dict(job,phase='done',warning=warning)
                print('已保存',folder.name,flush=True)
            except (ValueError,UserError) as exc:
                msg=str(exc) if isinstance(exc,UserError) or type(exc) is ValueError else '结果解析失败。'
                final=dict(job,phase='error',message=msg)
            except Exception as exc:
                print('本次处理异常',type(exc).__name__,flush=True)
                final=dict(job,phase='error',message='未能完成处理，请核对磁盘、原始音频和项目连接后重试。')
            finally:
                try:tmp.cleanup()
                except OSError:
                    print('请核实本地临时目录',tmp.name,flush=True)
                    final['warning']='本地临时目录未能清理，请核对启动窗口。'
            with self.lock:
                self.recent.appendleft(dict(final,finished=time.time()))
                self.current=None

    def records(self):
        for p in sorted(self.archive.iterdir(),reverse=True):
            if not REPORT.fullmatch(p.name) or not p.is_dir() or p.resolve()!=p:continue
            try:
                meta=json.loads(local_file(p,'record.json').read_bytes())
                if meta['run']==p.name:yield p,meta
            except (OSError,ValueError,KeyError,UserError):continue

    def summary(self):
        items=[]
        for p,meta in self.records():
            try:
                bank=meta['bank']
                fields={k:meta[k] for k in ('name','duration','run','created','hits','used','pcm_sha256','complete')}
                fields.update(release=meta.get('release'),policy_sha256=meta.get('policy_sha256'),
                              mode=bank['mode'],factory_count=len(bank['factory_words']),
                              private_count=len(bank['entries']),reviewed=(p/'听记.json').is_file())
                items.append(fields)
            except (ValueError,KeyError,TypeError):continue
        return items

    def demos(self):
        # Restrict local playback to explicitly whitelisted, non-call examples.
        paths=[]
        current=self.archive/'实测原声'
        try:
            manifest=local_file(current,'samples.json')
            if manifest.stat().st_size<=128*1024:
                rows=json.loads(manifest.read_text('utf-8-sig'))
                for row in rows if isinstance(rows,list) else []:
                    if not isinstance(row,dict):continue
                    name,scene,support=row.get('name'),row.get('scene'),row.get('support')
                    if not isinstance(name,str) or not SAMPLE_NAME.fullmatch(name):continue
                    if bool(scene)==bool(support):continue
                    if support and (not isinstance(support,str) or not WORD.fullmatch(support)):continue
                    if scene and (not isinstance(scene,str) or len(scene)>100):continue
                    paths.append((current,name,scene,support,row.get('sha256')))
        except (OSError,ValueError,UserError):pass
        previous=list(DEMOS)+list(REFERENCES)
        previous.extend(('R06',f'{letter}{k:02d}.wav') for letter,n in [('B',12),('T',6)] for k in range(1,n+1))
        for year,name in previous:
            paths.append((self.archive.parent/year/'实测原声',name,DEMOS.get((year,name)),REFERENCES.get((year,name)),None))
        demos={}
        for folder,name,scene,support,digest in paths:
            try:
                p=local_file(folder,name)
                if p.stat().st_size>12*1024*1024:continue
                if digest is not None and digest!=sha(p.read_bytes()):continue
                try:
                    with wave.open(str(p)) as f:duration=f.getnframes()/f.getframerate()
                except wave.Error:
                    # Python's wave reader does not accept e.g. IEEE float WAV.
                    # FFmpeg is the authoritative decoder when the user submits.
                    duration=None
                key=sha(str(p).encode())[:20]
                demos[key]=(p,dict(id=key,name=p.name,current=folder==current,scene=scene,
                                    support=support,duration=duration))
            except (OSError,ValueError,UserError,wave.Error,EOFError,ZeroDivisionError):continue
        return demos

    def read_report(self,ident,mode='result',strict=False):
        if not REPORT.fullmatch(ident):raise UserError('报告编号无效。')
        folder=self.archive/ident
        meta=json.loads(local_file(folder,'record.json').read_bytes())
        if meta['run']!=ident:raise UserError('本机记录编号不一致。')
        if mode=='audio':
            b=local_file(folder,'audio.wav').read_bytes()
            if sha(b)!=meta['audio_sha256']:raise UserError('音频指纹不一致。')
            return b
        out=report(meta,local_file(folder,'result.json').read_bytes())
        if mode=='gloss':return checked_glosses(meta,out)
        if 'local_glosses' in meta:
            try:out['gloss_ids']=list(checked_glosses(meta,out))
            except UserError as exc:out['gloss_warning']=str(exc)
        if (folder/'听记.json').exists() or (folder/'听记.json').is_symlink():
            try:
                review=json.loads(local_file(folder,'听记.json').read_bytes())
                out['review']=self.validate(review,out)
            except (OSError,ValueError,UserError,TypeError,KeyError,AttributeError):
                # A hand-edited or damaged sidecar must never hide the original.
                if strict:raise UserError('本机听记文件与报告不符，请先核对备份。')
                out['review_error']='本机听记文件未通过核对，保留三版原文。请另行导出新听记。'
        return out

    @staticmethod
    def validate(data,entry):
        m=entry['meta']
        if any(data.get(k)!=m[k] for k in ('run','audio_sha256','result_sha256')):
            raise UserError('听记未对应同一份报告。')
        rows=data.get('notes')
        if (not isinstance(rows,list) or len(rows)!=len(entry['rows']) or type(data.get('rev'))!=int):
            raise UserError('听记结构不完整。')
        notes=[]
        for note,s in zip(rows,entry['rows']):
            if (not isinstance(note,dict) or note.get('start')!=s['start'] or note.get('end')!=s['end']
                or any(note.get(k) not in opts for k,opts in RATINGS.items())
                or any(not isinstance(note.get(k),str) or len(note[k])>n for k,n in NOTE_FIELDS.items())
                or note['word'] and not WORD.fullmatch(note['word'])):
                raise UserError('请检查句段时间或听记内容。目标词限一至八个汉字、字母或数字。')
            notes.append({k:note[k] for k in ('start','end',*RATINGS,*NOTE_FIELDS)})
        return dict(run=m['run'],rev=data['rev'],audio_sha256=m['audio_sha256'],
                    release=entry['release'],policy_sha256=entry['policy_sha256'],
                    result_sha256=m['result_sha256'],notes=notes)

    def save_review(self,data):
        with self.review_lock:
            ident=data['run']
            entry=self.read_report(ident,strict=True)
            incoming=self.validate(data,entry)
            if incoming['rev']!=entry.get('review',{}).get('rev',0):
                raise UserError('另一页面已更新听记。请先导出当前内容，再刷新本页。')
            incoming['rev']+=1
            path=self.archive/ident/'听记.json'
            if path.exists():
                prior=path.with_name('听记-'+str(incoming['rev']-1)+'.json')
                if not prior.exists():atomic_config(prior,entry['review'])
            atomic_config(path,incoming)
            return incoming

    def ledger(self):
        records=[];missing=0
        for p,m in self.records():
            if not (p/'听记.json').exists():continue
            try:
                entry=self.read_report(p.name,strict=True)
                enabled={e['word']:e for e in m['bank']['entries']}
                for i,note in enumerate(entry['review']['notes']):
                    word=note['word']
                    if not word:continue
                    active=enabled.get(word,{})
                    same=m['pcm_sha256'] in (active.get('pcm_sha256'),active.get('parent_pcm'))
                    records.append(dict(run=p.name,name=m['name'],created=m['created'],index=i,**note,
                        release=entry['release'],policy_sha256=entry['policy_sha256'],
                        same=same,pcm_sha256=m['pcm_sha256'],personal_id=active.get('id'),
                        factory=word in m['bank']['factory_words']))
            except (OSError,UserError,ValueError,TypeError,KeyError):missing+=1
        return dict(rows=records,missing=missing)

def make_server(port=PORT,archive=ARCHIVE,remote=exchange):
    archive.mkdir(parents=True,exist_ok=True)
    desk=Desk(archive,remote)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def setup(self):
            super().setup()
            self.connection.settimeout(90)

        def send(self,code,payload,mime=None):
            data=payload if isinstance(payload,bytes) else emit_json(payload).encode()
            self.send_response(code)
            headers={
                'Content-Type':mime or 'application/json; charset=utf-8','Cache-Control':'no-store',
                'X-Frame-Options':'DENY','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer',
                'Cross-Origin-Resource-Policy':'same-origin','Permissions-Policy':'camera=(), microphone=(self), geolocation=()',
                'Content-Security-Policy':"default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src blob: 'self'; connect-src 'self'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
                'Content-Length':str(len(data)),
            }
            for k,v in headers.items():self.send_header(k,v)
            self.end_headers()
            self.wfile.write(data)

        def allow(self,public=False):
            if self.headers.get('Host')!=self.server.localhost:return False
            local='http://'+self.server.localhost
            if self.headers.get('Origin',local)!=local:return False
            if self.headers.get('Sec-Fetch-Site')=='cross-site' and not (self.path=='/' and self.command=='GET'):
                return False
            if not public and self.headers.get('X-Session')!=desk.session:return False
            return True

        def err(self,status,message):self.send(status,dict(error=message))

        def do_GET(self):
            try:self.get()
            except (BrokenPipeError,TimeoutError,ConnectionError):pass
            except UserError as exc:self.err(409,str(exc))
            except FileNotFoundError:self.err(404,'找不到该条记录。')
            except Exception:self.err(500,'无法加载本机记录。请检查文件是否完整。')

        def get(self):
            if self.path=='/alive' and self.allow(True) and self.headers.get('X-Control')==desk.control:
                return self.send(200,dict(app='Tailect / R08',busy=desk.busy()))
            if not self.allow(self.path=='/'):return self.err(403,'仅限本机页面，服务重启后请刷新。')
            if self.path=='/':return self.send(200,template(dict(token=desk.session)).encode(),'text/html; charset=utf-8')
            if self.path=='/status':return self.send(200,desk.status())
            if self.path=='/ledger':return self.send(200,desk.ledger())
            if self.path=='/index':
                demos=[row for path,row in desk.demos().values()]
                return self.send(200,dict(history=desk.summary(),demos=demos,library=desk.library.public()))
            if self.path.startswith('/voice/') and REPORT.fullmatch(self.path[7:]):
                return self.send(200,desk.library.listen(self.path[7:]),'audio/wav')
            if self.path.startswith('/gloss/'):
                rid,_,item=self.path[7:].partition('/')
                if REPORT.fullmatch(rid) and REPORT.fullmatch(item):
                    note=desk.read_report(rid,'gloss').get(item)
                    if note:return self.send(200,dict(note=note))
                return self.err(404,'这份报告没有对应的登记释义。')
            if self.path.startswith('/demo/'):
                item=desk.demos().get(self.path[6:])
                if item:return self.send(200,item[0].read_bytes(),'audio/wav')
            mode,_,ident=self.path[1:].partition('/')
            if mode in ('result','audio') and REPORT.fullmatch(ident):
                value=desk.read_report(ident,mode)
                return self.send(200,value,'audio/wav' if mode=='audio' else None)
            self.err(404,'找不到该条记录。')

        def do_POST(self):
            self.unread=0
            try:self.post()
            except (BrokenPipeError,TimeoutError,ConnectionError):pass
            except UserError as exc:
                # Windows can reset a socket with an unread request body, hiding
                # the rejection message. Only drain bounded, authorized uploads.
                while self.unread:
                    chunk=self.rfile.read(min(self.unread,1024*1024))
                    if not chunk:break
                    self.unread-=len(chunk)
                self.err(409,str(exc))
            except Exception:self.err(400,'未能处理请求，请核对文件和本机存储。')

        def post(self):
            if self.path=='/stop' and self.allow(True) and self.headers.get('X-Control')==desk.control:
                with desk.lock:
                    if desk.busy():return self.err(409,'仍在处理请求。')
                    desk.stopping=True
                self.send(200,dict(stopped=True))
                threading.Thread(target=self.server.shutdown,daemon=True).start()
                return
            limits={'/run':MAX_BYTES,'/teach':REF_BYTES,'/library':4096,'/cancel':4096,'/review':8*1024*1024}
            if self.path not in limits or not self.allow():return self.err(403,'请求已拒绝，请刷新启动页。')
            try:n=int(self.headers.get('Content-Length','0'))
            except ValueError:return self.err(400,'文件长度异常。')
            if not 0<n<=limits[self.path] or self.headers.get('Transfer-Encoding'):
                return self.err(413,'内容为空或超限。对话上限 256 MiB，示范上限 16 MiB，听记上限 8 MiB。')
            if self.path in ('/library','/cancel','/review'):
                data=json.loads(self.rfile.read(n))
                if not isinstance(data,dict):return self.err(400,'请求格式错误。')
                if self.path=='/cancel':
                    desk.cancel(data['id'])
                    return self.send(200,desk.status())
                if self.path=='/review':return self.send(200,desk.save_review(data))
                with desk.lock:
                    if desk.stopping or desk.busy():return self.err(409,'仍有任务在处理，暂不能修改词库。')
                    value=desk.library.change(data)
                return self.send(200,value)

            self.unread=n
            teaching=self.path=='/teach'
            if not teaching and any(h in self.headers for h in ('X-Word','X-Ref-Bytes','X-Clip','X-Local-Note')):
                raise UserError('识别只接受对话原声。')
            word=unquote(self.headers.get('X-Word','')).strip()
            if teaching and not word:raise UserError('请填写希望写出的词语。')
            name=nameonly(unquote(self.headers.get('X-Name','')))
            note=re.sub(r'[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]','',unquote(self.headers.get('X-Local-Note','')))[:100]
            clip=self.headers.get('X-Clip','')
            ident=desk.reserve(name,word,self.headers.get('X-Library'))
            tmp=None
            try:
                tmp=tempfile.TemporaryDirectory(dir=desk.archive,prefix='incoming-')
                folder=Path(tmp.name)/ident
                folder.mkdir()
                with (folder/'source.bin').open('xb') as f:
                    while n:
                        data=self.rfile.read(min(n,1024*1024))
                        if not data:raise ConnectionError()
                        self.unread-=len(data)
                        f.write(data)
                        n-=len(data)
                desk.enqueue(tmp,folder,note,clip)
            except Exception:
                desk.release(ident)
                if tmp:tmp.cleanup()
                raise
            self.send(202,dict(id=ident))

    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    server.localhost='127.0.0.1:'+str(server.server_port)
    server.control=desk.control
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
        if local_request(port,control,'alive').get('app')=='Tailect / R08':return port,control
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
        if not old:print('没有检测到本机 R08 服务。')
        elif local_request(*old,'stop').get('stopped'):print('本机 R08 服务已停止。远端实例不受影响。')
        else:print('仍有任务运行，未停止。请等处理完成后重试。');sys.exit(1)
        sys.exit(0)
    if old:
        url='http://127.0.0.1:'+str(old[0])+'/'
        print('已在运行',url)
        if not args.no_open:webbrowser.open(url+suffix)
        sys.exit(0)
    try:service=make_server(PORT)
    except OSError:
        print('无法监听本机端口 6028。请确认端口空闲后重试。');sys.exit(1)
    url='http://'+service.localhost+'/'
    atomic_config(STATE,dict(port=service.server_port,control=service.control))
    print('天台话听译对比  R08\n只在本机提供服务。请保留这个窗口。\n'+url,flush=True)
    if not args.no_open:webbrowser.open(url+suffix)
    try:service.serve_forever()
    except KeyboardInterrupt:print('服务退出。已发送的请求可能仍在完成。')
    finally:
        service.server_close()
        if STATE.exists() and json.loads(STATE.read_bytes()).get('control')==service.control:
            STATE.unlink()
