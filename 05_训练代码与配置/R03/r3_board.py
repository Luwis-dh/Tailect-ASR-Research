"""R03 display adapter for our own detached project board. Never expose beyond loopback."""
import sys,os,socket,hashlib,threading,time,re,json
from pathlib import Path as P
assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
home=P('/root/autodl-tmp/tt_asr_R01')
assert P.cwd()==home and hashlib.sha256(P('board.py').read_bytes()).hexdigest()=='79fd3e0e3d79b9fe3f81775351a0d0e2e5f38a1b9b2993db7a6ca5b71d340448'
import board as b
read0=b.read
def read(p,*a):
 d=read0(p,*a)
 if p==P('state/progress.json') and d.get('status')=='评估':
  run=d.get('run','')
  if re.fullmatch(r'R03_St_(?:E[23]|r02)',run):
   rec=read0(P('runs')/run/'progress.json')
   if rec.get('total')==302 and type(rec.get('done')) is int and 0<=rec['done']<=302:
    d=dict(d,step=rec['done'],total=302,ts=rec['ts'],issue='每版 302 批 · 已计入 %d 个请求 · 含原始输入和完整留白对照'%int(rec.get('scored',0)))
  elif type(d.get('step')) is not int:
   d=dict(d,step='待确认')
 return d
b.read=read
render=b.snapshot
def snapshot():
 html=render().decode('utf8').replace('R01','R03')
 html=re.sub(r'(<h1>[^<]*<b>[^<]*</b>)</strong>',r'\1',html)
 html=re.sub(r'(<h1>[^<]*<strong>[^<]*)</b></strong>',r'\1</strong>',html)
 return html.encode('utf8')
def checked():
 data=b.snapshot().decode()
 assert 'content="15"' in data and 'R03' in data
 print('[BOARD]',data.split('<header>')[1].split('<br>')[0],flush=True)
b.snapshot=snapshot
def serve():
 s=b.ThreadingHTTPServer(('127.0.0.1',6006),b.Web)
 f=P('state/board.pid');t=P('state/board.r3tmp')
 t.write_text(str(os.getpid())+'\n');t.replace(f)
 threading.Thread(target=b.monitor,daemon=True).start()
 s.serve_forever()
if __name__=='__main__':
 os.umask(0o077)
 if sys.argv[1:]==['--check']:checked()
 elif sys.argv[1:]==['--serve']:serve()
 else:raise ValueError('mode')
