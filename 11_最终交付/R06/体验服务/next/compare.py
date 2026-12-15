"""R06 专用回听。只向已经绑定的实例传送去元数据的 16 kHz WAV。"""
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
ARCHIVE = LOCAL / 'R06'
MAX_BYTES, MAX_SEC = 256*1024*1024, 1800
REF_BYTES = 16*1024*1024
PORT=6026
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
            if line.strip()==b'R06STAGE gpu' and stage:stage('gpu')
            if line.strip()==b'R06STAGE verify' and stage:stage('verify')
            if re.fullmatch(rb'R06FAIL [a-z]+',line.strip()):reason=line.split()[-1].decode()
            out.append(line)
        p.wait(timeout=15)
    finally:
        timer.cancel()
        if p.poll() is None:p.kill()
        p.stdout.close()
    if p.returncode:
        msg={'identity':'实例或工作目录已变更','upload':'音频传输或校验失败','gpu':'远端推理未完成，请核对模型部署和显存',
             'query':'找词未完成，请检查参考音是否清晰，或先移除参考音试用普通对比',
             'result':'结果文件无效','request':'无法创建临时目录'}.get(reason,'连接中断或超时，请检查实例状态与项目连接')
        raise UserError(msg+'。如已传输，请核查启动窗口中的本次临时目录。')
    return b''.join(out)

def exchange(wav,stage,ref=None):
    stage('identity')
    if ad('run','hostname && pwd').strip().splitlines()!=[HOST.encode(),BASE.encode()]:
        raise UserError('实例或工作目录与绑定不符，未发送录音。')
    private='R06/io/compare_'+secrets.token_hex(16)
    print('本次临时目录',private,flush=True)
    module='query6' if ref else 'compare6'
    begin=f"""set -eo pipefail
umask 077
stage=identity
trap 'echo R06FAIL $stage' ERR
test "$(hostname)" = "{HOST}"
test "$(pwd)" = "{BASE}"
source env.sh
test -f R06/{module}.py
stage=request
d={private}
mkdir -- "$d"
clean_request() {{
    unlink "$d/input.wav" 2>/dev/null || :
    unlink "$d/ref.wav" 2>/dev/null || :
    unlink "$d/output.json" 2>/dev/null || :
    rmdir -- "$d" || echo R06UNCLEAN
}}
trap clean_request EXIT
stage=upload
"""
    arg=' "$d/ref.wav"' if ref else ''
    end=f"""stage={'query' if ref else 'gpu'}
echo R06STAGE gpu
python R06/{module}.py "$d/input.wav" "$d/output.json"{arg} </dev/null >/dev/null || test "$?" = 2
stage=result
echo R06STAGE verify
test -s "$d/output.json"
echo "R06RESULT $(sha256sum "$d/output.json" | cut -c1-64)"
base64 -w 0 "$d/output.json"
echo
echo R06DONE
"""
    stage('transfer')
    with tempfile.TemporaryDirectory(prefix='r06-bridge-') as tmp:
        script=Path(tmp)/'run.sh'
        with script.open('wb') as f:
            f.write(begin.encode('ascii'))
            for path,filename in [(wav,'input.wav'),(ref,'ref.wav')]:
                if not path:continue
                digest=hashlib.sha256()
                f.write(f"base64 -d > \"$d/{filename}\" <<'END_R06_AUDIO'\n".encode('ascii'))
                with path.open('rb') as src:
                    while chunk:=src.read(49152):
                        digest.update(chunk)
                        f.write(base64.b64encode(chunk)+b'\n')
                f.write(f"END_R06_AUDIO\necho '{digest.hexdigest()}  {private}/{filename}' | sha256sum -c - >/dev/null\n".encode('ascii'))
            f.write(end.encode('ascii'))
        reply=ad('script',script.as_posix(),stage=stage)
    warning='远端清理未完成，请核查启动窗口中的本次临时目录。' if b'R06UNCLEAN' in reply else ''
    if warning: print(warning,private,flush=True)
    m=re.search(rb'^R06RESULT ([0-9a-f]{64})\r?\n([a-zA-Z0-9+/=]+)\r?\nR06DONE\r?$',reply,re.M)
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
    timing={k:result.get(k) for k in ('elapsed','peak_mib','old_sec','new_sec','old_calls','new_calls')}
    if 'ref_sha256' in meta:
        query=result.get('query')
        if not isinstance(query,list) or len(query)>5:raise UserError('找词结果缺失或格式异常。')
        items={}
        for hit in query:
            if not isinstance(hit,dict) or not all(type(hit.get(k)) in (int,float) for k in ('start','end','score','rank')):
                raise UserError('找词结果字段异常。')
            a,b,score,rank=hit['start'],hit['end'],hit['score'],hit['rank']
            if not (0<=a<b<=meta['duration']+.1 and 0<=score<=1 and type(rank)==int and 1<=rank<=5 and rank not in items):
                raise UserError('找词时间、排序或分数异常。')
            items[rank]=dict(start=a,end=b,score=score,rank=rank)
        timing['query']=[items[n] for n in sorted(items)]
        timing['ref_calls']=result.get('ref_calls')
    return dict(meta=meta,rows=rows,complete=complete,version=str(result.get('version','R06')),**timing)

def template(info):
    return (HERE/'index.html').read_text('utf-8').replace('/*INIT*/',js(info))

def save(folder,entry):
    dump(folder/'record.json',entry['meta'])
    page=template(dict(offline=entry))
    (folder/'回听.html').write_text(page,'utf-8')

def process(src,folder,name,update,remote,note=''):
    start=time.monotonic()
    update('convert')
    dest=folder/'audio.wav'
    conversion={}
    seconds=decode(src,dest,conversion)
    src.unlink() # Only the temporary, unmodified local upload copy created in this run.
    ref=folder/'ref.wav'
    source=folder/'ref.bin'
    if source.exists():
        opts={}
        try:duration=decode(source,ref,opts,reference=True)
        except ValueError as e:raise UserError('参考音频 · '+str(e))
        source.unlink()
        conversion.update(ref_sha256=sha(ref.read_bytes()),ref_duration=duration,ref_note=note,ref_channel=opts.get('channel'))
        raw,warning=remote(dest,update,ref)
    else:raw,warning=remote(dest,update)
    update('save')
    info=dict(name=name,run=folder.name,duration=seconds,peaks=peaks(dest),**conversion,created=datetime.datetime.now().isoformat(timespec='seconds'),
              audio_sha256=sha(dest.read_bytes()),result_sha256=sha(raw),wall=round(time.monotonic()-start,2),warning=warning)
    entry=report(info,raw)
    (folder/'result.json').write_bytes(raw)
    save(folder,entry)

class Desk:
    def __init__(self,archive,remote):
        self.archive=archive;self.remote=remote
        self.lock=threading.Lock();self.active=threading.Lock()
        self.session=secrets.token_hex(24)
        self.current=dict(phase='idle')
    def status(self):
        with self.lock:return {**self.current,'busy':self.active.locked()}
    def update(self,phase,**kw):
        with self.lock:self.current.update(phase=phase,**kw)
    def reset(self,ident,name):
        with self.lock:self.current=dict(id=ident,name=name,phase='receive',start=time.time())
    def worker(self,tmp,folder,name,note):
        try:
            process(folder/'source.bin',folder,name,self.update,self.remote,note)
            ident=folder.name
            folder.rename(self.archive/ident)
            self.update('done')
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
                if meta.get('run')==p.name:items.append(dict(**{k:meta[k] for k in ('name','duration','run','created')},reference='ref_sha256' in meta))
            except Exception:continue
        return items
    def demos(self):
        candidates=[*sorted((self.archive/'实测原声').glob('*.wav')),*
                    [self.archive.parent/'R05'/'实测原声'/x for x in ('72081.wav','C14.wav','M040.wav')]]
        return {sha(str(p).encode())[:20]:p for p in candidates if p.is_file() and not p.is_symlink() and p.stat().st_size<=12*1024*1024}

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
                return self.send(200,dict(app='Tailect / R06',busy=desk.active.locked()))
            if not self.allow(self.path=='/'):return self.err(403,'仅限本机页面，服务重启后请刷新。')
            if self.path=='/':return self.send(200,template(dict(token=desk.session)).encode(),'text/html; charset=utf-8')
            if self.path=='/status':return self.send(200,desk.status())
            if self.path=='/index':
                demos=[dict(id=k,name=p.name,current=p.parent.parent==desk.archive) for k,p in desk.demos().items()]
                return self.send(200,dict(history=desk.summary(),demos=demos))
            if self.path.startswith('/demo/'):
                path=desk.demos().get(self.path[6:])
                if path:return self.send(200,path.read_bytes(),'audio/wav')
            mode,_,ident=self.path[1:].partition('/')
            if mode in ('result','audio','ref') and REPORT.fullmatch(ident):
                folder=desk.archive/ident
                if folder.resolve().parent!=desk.archive.resolve():return self.err(403,'无效目录。')
                meta=json.loads((folder/'record.json').read_bytes())
                if meta['run']!=ident: return self.err(409,'本机记录编号不一致。')
                if mode=='result':return self.send(200,report(meta,(folder/'result.json').read_bytes()))
                if mode=='ref' and 'ref_sha256' not in meta:return self.err(404,'这条记录未选择参考音。')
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
            if self.path!='/run' or not self.allow():return self.err(403,'请求已拒绝，请刷新启动页。')
            try:
                nr=int(self.headers.get('X-Ref-Bytes','0'))
                n=int(self.headers.get('Content-Length','0'))-nr
            except ValueError:return self.err(400,'音频长度异常。')
            if not (0<n<=MAX_BYTES and 0<=nr<=REF_BYTES) or self.headers.get('Transfer-Encoding'):
                return self.err(413,'录音不得为空，原声上限 256 MiB，参考音上限 16 MiB。')
            if not desk.active.acquire(False):return self.err(409,'已有任务进行中，请稍候。')
            tmp=None
            try:
                ident=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_')+secrets.token_hex(6)
                name=nameonly(unquote(self.headers.get('X-Name','')))
                note=re.sub(r'[\x00-\x1f\x7f\u202a-\u202e\u2066-\u2069]','',unquote(self.headers.get('X-Local-Note','')))[:100] if nr else ''
                desk.reset(ident,name)
                tmp=tempfile.TemporaryDirectory(dir=desk.archive,prefix='incoming-')
                folder=Path(tmp.name)/ident;folder.mkdir()
                for filename,size in [('source.bin',n),('ref.bin',nr)]:
                    if not size:continue
                    with (folder/filename).open('xb') as f:
                        while size:
                            data=self.rfile.read(min(size,1024*1024))
                            if not data:raise ConnectionError()
                            f.write(data);size-=len(data)
                threading.Thread(target=desk.worker,args=(tmp,folder,name,note),daemon=False).start()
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
        if local_request(port,control,'alive').get('app')=='Tailect / R06':return port,control
    except (OSError,ValueError,TypeError,KeyError,http.client.HTTPException):pass

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--no-open',action='store_true')
    parser.add_argument('--stop',action='store_true')
    args=parser.parse_args()
    old=existing()
    if args.stop:
        if not old:print('没有检测到本机 R06 服务。')
        elif local_request(*old,'stop').get('stopped'):print('本机 R06 服务已停止。远端实例不受影响。')
        else:print('仍有任务运行，未停止。请等处理完成后重试。');sys.exit(1)
        sys.exit(0)
    if old:
        url='http://127.0.0.1:'+str(old[0])+'/'
        print('已在运行',url)
        if not args.no_open:webbrowser.open(url)
        sys.exit(0)
    try:service=make_server(PORT)
    except OSError as e:
        if e.errno not in (98,48,10048):raise
        service=make_server(0)
    url='http://'+service.localhost+'/'
    dump(STATE,dict(port=service.server_port,control=service.control))
    print('天台话听译对比  R06\n只在本机提供服务。请保留这个窗口。\n'+url,flush=True)
    if not args.no_open:webbrowser.open(url)
    try:service.serve_forever()
    except KeyboardInterrupt:print('服务退出。已发送的请求可能仍在完成。')
    finally:
        service.server_close()
        if STATE.exists() and json.loads(STATE.read_bytes()).get('control')==service.control:
            STATE.unlink()
