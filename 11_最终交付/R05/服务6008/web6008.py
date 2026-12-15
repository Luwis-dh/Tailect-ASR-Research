import os,sys,time,threading,json,fcntl,traceback,importlib.util,wave
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('webcore',D/'listen.py')
lib=importlib.util.module_from_spec(spec)
spec.loader.exec_module(lib)
import torch,numpy as np
from passage import Passage
from secondlook import addcheck
os.umask(0o077)
samples={'hat':('hat','72081'),'change':('q04','C14'),'contrast':('q04','M040')}
def pcm(name):
 with wave.open(str(D/'demos'/(name+'.wav'))) as w:
  assert (w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,16000)
  return w.readframes(w.getnframes())
busy=threading.Lock()
torch.set_num_threads(1)
class Handler(BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def send(self,status,v,mime=None):
  html=isinstance(v,bytes)
  data=v if html else json.dumps(v,ensure_ascii=False,allow_nan=False).encode()
  self.send_response(status)
  self.send_header('Content-Type',mime or ('text/html' if html else 'application/json')+'; charset=utf-8')
  self.send_header('Cache-Control','no-store')
  self.send_header('X-Frame-Options','DENY')
  self.send_header('Content-Length',str(len(data)))
  self.end_headers()
  self.wfile.write(data)
 def do_GET(self):
  if self.path.split('?')[0]=='/':self.send(200,(D/'web6008.html').read_bytes())
  elif self.path in ('/demo60081.wav','/demo60082.wav','/demo60083.wav'):
   self.send(200,(D/self.path[1:]).read_bytes(),'audio/wav')
  else:self.send(404,{})
 def do_POST(self):
  if self.path!='/run':return self.send(404,{})
  if 'X-Ref' not in self.headers:return self.send(400,{'error':'请求格式错误'})
  if not busy.acquire(False):return self.send(429,{'error':'已有录音在识别，请稍后重试'})
  try:
   self.connection.settimeout(60)
   n=int(self.headers.get('Content-Length',0))
   size=int(self.headers.get('X-Ref',0))
   sample=self.headers.get('X-Sample','')
   if sample:
    if sample not in samples or n:raise ValueError()
    refname,clip=samples[sample]
    b=pcm(refname);size=len(b);data=b+pcm(clip);n=len(data)
   else:
    if not (0<=size<=960000 and 6400<=n-size<=57600000 and n%2==size%2==0):raise ValueError()
    data=self.rfile.read(n)
   if len(data)!=n:raise ValueError()
   x=np.frombuffer(data,dtype='<i2').astype('float32')/32768.
   w=x[:size//2];x=x[size//2:]
   t=time.monotonic()
   with open(D/'gpu.lock','a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ref=None;p=None
    if size:
     ref={'meaning':'自选词'}
     span='' if sample else self.headers.get('X-Span','')
     if span:
      a,b=map(float,span.split(','))
      if not 0<=a<b<=len(w)/16000 or b-a>10:raise ValueError()
      ref['span']=[a,b];p=Passage(f,w,a,b)
     else:f.register(w,'自选词')
    result=lib.run(r,x)
    lib.annotate(f,x,result,ref,p)
    if ref:addcheck(f,x,result,w,ref)
    torch.cuda.synchronize()
    result['elapsed']=round(time.monotonic()-t,2)
    self.send(200,result)
  except BlockingIOError:self.send(429,{'error':'GPU 使用中，请稍后重试'})
  except ValueError:self.send(400,{'error':'请检查录音长度、参考词声音和起止秒数'})
  except (ConnectionError,TimeoutError):pass
  except Exception as e:
   print('error',type(e).__name__,traceback.extract_tb(e.__traceback__)[-1].lineno)
   self.send(500,{'error':'识别未完成，请尝试较短的录音'})
  finally:
   f.register()
   busy.release()
server=ThreadingHTTPServer(('0.0.0.0',6008),Handler)
r=lib.Safe();f=lib.Finder()
print('READY',os.getpid())
server.serve_forever()
