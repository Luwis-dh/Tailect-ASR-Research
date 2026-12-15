"""Low-volume, read-only pulse for long running experiments. No model text or filenames."""
import json,os,re,socket,subprocess,time,datetime,shutil
from pathlib import Path as P
assert socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c' and P.cwd()==P('/root/autodl-tmp/tt_asr_R01')
now=time.time()
def read(p):
 try:return json.loads(p.read_bytes())
 except (OSError,ValueError):return {}
def live(pid):
 try:return int(pid)>0 and (P('/proc')/str(pid)).exists()
 except:return False
def recent(folder,name):
 path=P(folder)/name
 return int(now-path.stat().st_mtime) if path.exists() else -1
def stat(p):
 return [p.get(k)for k in ['run','step','total','event','status']]+[int(now-p['ts']) if isinstance(p.get('ts'),(int,float)) else None]
D=P('state');state={};bad=[];complete=[];queues=[];work=[];lost=[]
for p in sorted(D.glob('R03_*.pid')):
 k=p.stem
 if not re.fullmatch(r'R03_[A-Za-z0-9_]+',k):continue
 rc=p.with_suffix('.rc')
 if rc.is_file():
  if rc.read_text().strip()!='0':bad.append(k)
  complete.append((rc.stat().st_mtime,k[4:]))
  continue
 if not live(p.read_text().strip()):lost.append(k);continue
 if re.fullmatch('R03_Q[0-9]+',k):queues.append(k[4:]);continue
 row=dict(job=k[4:],age=recent('logs',k+'.log'),elapsed=recent('state',k+'.pid'))
 if k.endswith(('train','pause','resume')):
  folder=P('runs')/(k[:-6] if k.endswith('resume') else k[:-5]);st=read(folder/'status.json')
  row.update(progress=stat(st),last=read(folder/'latest.json').get('step'),best=read(folder/'best_proxy.json').get('step'))
 work.append(row)
state.update(ts=datetime.datetime.now().astimezone().isoformat(),active=work,queue=queues,lost=lost,rc_nonzero=bad,
             last=[k for t,k in sorted(complete)[-4:]],free=round(shutil.disk_usage('.').free/2**30,2),
             progress=stat(read(D/'progress.json')),gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip())
print('PULSE '+json.dumps(state,ensure_ascii=False,separators=(',',':')))
