"""Schedule independent commands on our single device; no power actions, no recurring scheduling."""
import json,os,time,sys,subprocess,fcntl,hashlib,argparse,re,socket,shutil
from pathlib import Path as P
def valid(job):return re.fullmatch(r'R03_[a-zA-Z0-9_]+',job)
def update(f,d):
 t=f.with_suffix('.next');t.write_text(json.dumps(d,ensure_ascii=False));t.replace(f)
def main():
 p=argparse.ArgumentParser()
 p.add_argument('--after',nargs='*',default=[])
 p.add_argument('--run',required=True);p.add_argument('--phase',required=True)
 p.add_argument('--progress');p.add_argument('--min-space',type=int,default=6)
 p.add_argument('--cmd',nargs=argparse.REMAINDER,required=True)
 a=p.parse_args()
 assert socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c' and P.cwd()==P('/root/autodl-tmp/tt_asr_R01')
 assert valid(a.run) and all(valid(x) for x in a.after) and a.cmd
 parent=P('state');q=P(a.phase)
 assert q.parent==P('.') and valid(q.stem)
 phase=json.loads(q.read_text())
 assert phase['run']==a.run
 print('[QUEUE]',a.run,a.after,flush=True)
 for job in a.after:
  f=parent/(job+'.rc');pid=int((parent/(job+'.pid')).read_text())
  while not f.exists():
   if not P('/proc',str(pid)).exists():
    time.sleep(3)
    if not f.exists():raise RuntimeError('prior exit unknown')
   time.sleep(4)
  if f.read_text().strip()!='0':raise RuntimeError('prior failed '+job)
 with (parent/'R03_gpu.lock').open('a') as g:
  fcntl.flock(g,fcntl.LOCK_EX)
  if shutil.disk_usage('.').free<(a.min_space<<30):raise RuntimeError('space')
  busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
  if busy:raise RuntimeError('another GPU workload')
  subprocess.run([sys.executable,'board.py',a.phase],check=True)
  print('[START]',a.run,time.time(),flush=True)
  start=time.time()
  c=subprocess.Popen(a.cmd)
  while c.poll() is None:
   if a.progress:
    f=P(a.progress)
    try:
     x=json.loads(f.read_text())
     if x['ts']>=start:
      update(parent/'progress.json',dict(run=a.run,ts=x['ts'],status='评估',step=x['step'],total=x['total'],issue='模型 '+str(x.get('tag',''))+' · 当前组进度'))
    except (OSError,KeyError,ValueError):pass
   try:c.wait(timeout=4)
   except subprocess.TimeoutExpired:pass
  print('[RESULT]',a.run,c.returncode,time.time()-start,flush=True)
  if a.progress:
   update(parent/'progress.json',dict(run=a.run,ts=time.time(),status='完成' if not c.returncode else '失败',issue='等待汇总' if not c.returncode else '请检查日志'))
  return c.returncode
if __name__=='__main__':raise SystemExit(main())
