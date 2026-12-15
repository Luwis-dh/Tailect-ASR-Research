"""Windows-only local view. No port forward for this service; SQLite votes never leave the computer."""
import io,os,re,sys,json,time,secrets,sqlite3,threading,socket
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
from pathlib import Path as P
import soundfile as sf
from prepare import HERE,sourcefile,digest,SOURCES
SOURCE={'scene':'情景录音','yubao_sentence':'语保录音','luyin':'朗读 · 录音','magic':'朗读 · 自由表达','douyin':'短视频','ttrjs':'节目'}
TAGS={'已看参考','漏句','否定','改口','数字/约数','土话','误译','重复','凭空补全'}
CHOICES={'a','b','both','neither','unsure','skip','undo'}
def pack(d):return json.dumps(d,ensure_ascii=False,separators=(',',':')).encode()
def load():
 raw=json.loads((HERE/'matched.json').read_bytes())
 assert len(raw)>0 and len({x['id'] for x in raw})==len(raw)
 for r in raw:
  assert r['source'] in SOURCES and re.fullmatch('[a-f0-9]{24}',r['id']) and len(r['pcm'])==64
 return {x['id']:x for x in raw}
class Conflict(Exception):pass
class Store:
 def __init__(self,db,items):
  self.items=items;self.key=secrets.token_hex(32);self.lock=threading.RLock()
  self.db=sqlite3.connect(db,check_same_thread=False,timeout=4)
  with self.db:
   self.db.execute('PRAGMA secure_delete=ON')
   self.db.execute('CREATE TABLE IF NOT EXISTS votes(id TEXT PRIMARY KEY, choice TEXT NOT NULL,tags TEXT,note TEXT,when_utc INTEGER NOT NULL, model_a TEXT, model_b TEXT, pcm TEXT)')
   self.db.execute('CREATE TABLE IF NOT EXISTS opened(id TEXT PRIMARY KEY, when_utc INTEGER NOT NULL)')
   self.db.execute('CREATE TABLE IF NOT EXISTS acknowledgements(id TEXT PRIMARY KEY, receipt TEXT NOT NULL)')
 def reveal(self,d):
  if type(d)!=dict or set(d)!={'id'} or not isinstance(d['id'],str) or d['id'] not in self.items:return None
  q=self.items[d['id']]
  with self.lock,self.db:self.db.execute('INSERT OR IGNORE INTO opened VALUES(?,?)',(d['id'],int(time.time())))
  return {k:q[k] for k in ('model_a','model_b','ref')}
 def get(self,focus,skip):
  with self.lock:answered={i for i, in self.db.execute('select id from votes') if i in self.items}
  state=dict(done=len(answered),total=len(self.items),csrf=self.key)
  ids=[i for i in self.items if i not in answered]
  if not ids:return dict(state,finished=True)
  key=focus if focus in ids else next((i for i in ids if i!=skip),ids[0])
  q=self.items[key]
  with self.lock:revealed=bool(self.db.execute('SELECT 1 FROM opened WHERE id=?',(key,)).fetchone())
  return dict(state,source=SOURCE[q['source']],revealed=revealed,**{k:q[k] for k in ('id','seconds','a','b')})
 def post(self,d):
  if type(d)!=dict or set(d)-{'id','choice','note','tags','receipt'}:return False
  k=d.get('id');c=d.get('choice');tags=d.get('tags',[]);note=d.get('note','')
  if not isinstance(k,str) or k not in self.items or not isinstance(c,str) or c not in CHOICES:return False
  if not isinstance(tags,list) or len(tags)>len(TAGS) or not all(isinstance(x,str) and x in TAGS for x in tags):return False
  if not isinstance(note,str) or len(note)>200 or '\x00' in note:return False
  q=self.items[k]
  with self.lock,self.db:
   if c not in ('undo','skip') and self.db.execute('SELECT 1 FROM opened WHERE id=?',(k,)).fetchone() and '已看参考' not in tags:tags=tags+['已看参考']
   receipt=None
   if c=='undo':
    proof=d.get('receipt')
    if not isinstance(proof,str) or not re.fullmatch('[a-f0-9]{48}',proof):raise Conflict()
    op=self.db.execute('DELETE FROM acknowledgements WHERE id=? AND receipt=?',(k,proof))
    if op.rowcount!=1:raise Conflict()
    self.db.execute('DELETE FROM votes WHERE id=?',(k,))
   else:
    if self.db.execute('SELECT 1 FROM votes WHERE id=?',(k,)).fetchone():raise Conflict()
    receipt=secrets.token_hex(24)
    self.db.execute('INSERT INTO votes VALUES(?,?,?,?,?,?,?,?)',(k,c,json.dumps(tags,ensure_ascii=False),note,int(time.time()),q['model_a'],q['model_b'],q['pcm']))
    self.db.execute('INSERT INTO acknowledgements VALUES(?,?)',(k,receipt))
  return dict(ok=True,receipt=receipt)
def sound(q):
 x,s=sf.read(sourcefile(q['local']),dtype='float32',always_2d=True)
 if digest(x,s)!=q['pcm']:raise ValueError('changed')
 b=io.BytesIO();sf.write(b,x,s,format='WAV',subtype='PCM_16')
 return b.getvalue()
class Handler(BaseHTTPRequestHandler):
 server_version='Tiantai';sys_version=''
 def log_message(self,*a):pass
 def ready(self):
  host='127.0.0.1:'+str(self.server.server_port)
  public_page=(self.command in ('GET','HEAD') and self.path in ('/','/listen') and not self.headers.get_all('Origin') and
     self.headers.get('Sec-Fetch-Mode')=='navigate' and self.headers.get('Sec-Fetch-Dest')=='document')
  return (self.client_address[0]=='127.0.0.1' and self.headers.get_all('Host')==[host] and
    self.headers.get_all('Origin',['http://'+host])==['http://'+host] and (public_page or self.headers.get('Sec-Fetch-Site','none') in ('same-origin','none')))
 def answer(self,code,data=b'',kind='text/plain; charset=utf-8',more=None):
  self.send_response(code)
  for k,v in {'Content-Type':kind,'Content-Length':str(len(data)),'Cache-Control':'no-store, private','X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer','Cross-Origin-Resource-Policy':'same-origin','X-Frame-Options':'SAMEORIGIN','Content-Security-Policy':"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src 'self'; img-src 'self' data:; connect-src 'self'; frame-src 'self' http://127.0.0.1:6006; frame-ancestors 'self'; form-action 'none'; base-uri 'none'",**(more or {})}.items():self.send_header(k,v)
  self.end_headers()
  if self.command!='HEAD':self.wfile.write(data)
 def obj(self,data):self.answer(200,pack(data),'application/json; charset=utf-8')
 def do_HEAD(self):self.do_GET()
 def do_GET(self):
  if not self.ready():return self.answer(403)
  p=urlsplit(self.path);path=p.path
  if path in ['/','/listen']:
   return self.answer(200,(HERE/('index.html' if path=='/' else 'listen2.html')).read_bytes(),'text/html; charset=utf-8')
  if path=='/api/next':
   fields=parse_qs(p.query)
   return self.obj(self.server.store.get(fields.get('focus',[''])[0],fields.get('skip',[''])[0]))
  m=re.fullmatch(r'/audio/([a-f0-9]{24})[.]wav',path)
  if not m or m[1] not in self.server.store.items:return self.answer(404)
  try:buf=sound(self.server.store.items[m[1]])
  except (ValueError,RuntimeError,OSError):return self.answer(410)
  headers={'Accept-Ranges':'bytes'}
  r=self.headers.get('Range')
  if not r:return self.answer(200,buf,'audio/wav',headers)
  m=re.fullmatch(r'bytes=(\d{1,10})-(\d{0,10})',r)
  n=len(buf)
  if not m or int(m[1])>=n or m[2] and int(m[1])>int(m[2]):return self.answer(416,more={'Content-Range':f'bytes */{n}'})
  i=int(m[1]);j=min(n-1,int(m[2] or n-1));headers['Content-Range']=f'bytes {i}-{j}/{n}'
  return self.answer(206,buf[i:j+1],'audio/wav',headers)
 def do_POST(self):
  if not self.ready() or not secrets.compare_digest(self.headers.get('X-CSRF','').encode(),self.server.store.key.encode()):return self.answer(403)
  if self.path not in ('/api/vote','/api/reveal') or self.headers.get_content_type()!='application/json' or self.headers.get('Transfer-Encoding'):return self.answer(400)
  n=self.headers.get('Content-Length','')
  if not re.fullmatch('[0-9]{1,4}',n) or int(n)>4096:return self.answer(413)
  try:
   d=json.loads(self.rfile.read(int(n)))
   if self.path=='/api/reveal':
    result=self.server.store.reveal(d)
    return self.obj(result) if result else self.answer(422)
   ok=self.server.store.post(d)
  except Conflict:return self.answer(409)
  except (ValueError,TypeError,UnicodeError):ok=False
  if not ok:return self.answer(422)
  return self.obj(ok)
class Loopback(ThreadingHTTPServer):
 allow_reuse_address=False
 def server_bind(self):
  if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
  super().server_bind()
 def get_request(self):
  s,a=super().get_request();s.settimeout(8);return s,a
 def handle_error(self,request,client_address):pass
def serve(port=6016,db=HERE/'feedback.sqlite3'):
 http=Loopback(('127.0.0.1',port),Handler)
 http.store=Store(db,load())
 return http
if __name__=='__main__':
 s=serve()
 (HERE/'listener.pid').write_text(str(os.getpid()))
 print('[READY]',s.server_port,len(s.store.items),flush=True)
 s.serve_forever()
