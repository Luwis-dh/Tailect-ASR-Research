"""Serial scheduler for a single already-allocated GPU. Pinned inputs and immutable per-stage receipts.
Start in the verified project root. Each step checks predecessors and safe space. No power control."""
import json,os,sys,time,re,signal,socket,subprocess,shutil,fcntl,hashlib,datetime
from pathlib import Path as P
D=P('state');LOG=P('logs')
def stamp():return datetime.datetime.now().astimezone().isoformat()
def read(p):return json.loads(P(p).read_text())
def save(path,d):
 path=P(path);f=path.with_suffix('.tmp');f.write_text(json.dumps(d,ensure_ascii=False));f.replace(path)
def sha(f):
 with P(f).open('rb') as t:return hashlib.file_digest(t,'sha256').hexdigest()
def okname(n):return re.fullmatch('R03_[A-Za-z0-9_]+',n)
def host():
 assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
 assert P.cwd()==P('/root/autodl-tmp/tt_asr_R01') and P('env.sh').is_file()
def waitjob(k):
 assert okname(k)
 f=D/(k+'.rc');p=D/(k+'.pid')
 pid=int(p.read_text())
 while not f.exists():
  if not P('/proc',str(pid)).exists():
   time.sleep(3)
   if not f.exists():raise RuntimeError('unknown prior job exit '+k)
  time.sleep(5)
 return int(f.read_text())
def check_output(stage):
 for file in stage.get('require',[]):
  if not P(file).is_file() or P(file).stat().st_size<=1:return False
 if stage.get('updates'):
  root=P('runs')/stage['run']
  last=read(root/'latest.json')
  if last['step']!=stage['updates'] or not last['verified_reload']:return False
  for f in ('latest.json','best_proxy.json'):
   d=read(root/f);q=root/d['path']
   for name,digest in d['hashes'].items():
    if sha(q/name)!=digest:return False
 return True
def monitor(stage,begin):
 path=stage.get('progress')
 if not path:return
 try:
  d=read(path)
  if d.get('ts',0)<begin:return
  ident=d.get('tag',d.get('stage',''))
  step=d.get('done',d.get('step'))
  if step is None:return
  save(D/'progress.json',dict(run=stage['run'],step=step,total=d['total'],ts=d['ts'],status=stage['status'],issue='当前子项 '+str(ident)+' · 各组分开计数'))
 except (FileNotFoundError,ValueError,KeyError):pass
def execute(s,header,config):
 k=s['job'];host();assert okname(k) and okname(s['run'])
 pid=D/(k+'.pid');rc=D/(k+'.rc');log=LOG/(k+'.log');receipt=D/(k+'.receipt.json')
 assert not any(p.exists() for p in (pid,rc,log,receipt))
 for name in s['scripts']:
  if sha(name)!=config['hashes'][name]:raise RuntimeError('code identity mismatch '+name)
 free=shutil.disk_usage('.').free
 if free < (s.get('space',6)<<30):raise RuntimeError('not enough space')
 active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
 if active:raise RuntimeError('GPU in use; investigate before resuming')
 assert not P('state/R03_HOLD').exists()
 now=time.time();phase={**header,**{f:s[f] for f in ('task','run','stage','status','next','count','issue')}}
 f=D/(k+'.phase.json');save(f,phase)
 subprocess.run([sys.executable,'board.py',str(f)],check=True)
 print('[START]',k,stamp(),s['cmd'],flush=True)
 with log.open('xb') as g:
  c=subprocess.Popen(s['cmd'],stdout=g,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
  pid.write_text(str(c.pid))
  while c.poll() is None:
   monitor(s,now)
   try:c.wait(timeout=6)
   except subprocess.TimeoutExpired:pass
  g.flush();os.fsync(g.fileno())
  returncode=c.returncode
 try:verified=returncode==0 and check_output(s)
 except Exception as e:
  print('[CHECK]',k,type(e).__name__,flush=True);verified=False
 outcome=returncode if returncode else 0 if verified else 3
 if s.get('progress'):
  save(D/'progress.json',dict(run=s['run'],ts=time.time(),status='完成' if verified else '失败',issue='已保存记录' if verified else '请查看退出状态'))
 doc=dict(stage=s,pid=c.pid,begin=now,end=time.time(),exit=returncode,verified=verified,log_hash=sha(log),artifacts={k:sha(k) for k in s.get('require',[]) if P(k).is_file()})
 save(receipt,doc);rc.write_text(str(outcome)+'\n')
 print('[RESULT]',k,outcome,round(doc['end']-now,1),stamp(),flush=True)
 return outcome
def main():
 host();os.umask(0o077)
 config=read(sys.argv[1]);ver=sha(sys.argv[1])
 assert config['hashes']['r3_pipeline2.py']==sha(__file__)
 print('[PLAN]',ver,config['wait'],[x['job']for x in config['stages']],flush=True)
 names=[x['job']for x in config['stages']]
 assert len(set(names))==len(names)
 for s in config['stages']:
  for name in s['scripts']:assert sha(name)==config['hashes'][name],name
  assert okname(s['job']) and s['cmd'][0] in ['python','bash']
  assert not (D/(s['job']+'.pid')).exists() and not (LOG/(s['job']+'.log')).exists()
 if '--check' in sys.argv:return 0
 state={job:waitjob(job) for job in config['wait']}
 print('[WAITED]',state,flush=True)
 with (D/'R03_gpu.lock').open('a') as g:
  fcntl.flock(g,fcntl.LOCK_EX)
  for s in config['stages']:
   if P('state/R03_HOLD').exists():print('[PAUSE]',s['job']);return 10
   if any(state.get(k)!=0 for k in s.get('needs',[])):
    print('[BLOCKED]',s['job'],s['needs'],flush=True);state[s['job']]=11;continue
   state[s['job']]=execute(s,config['header'],config)
   time.sleep(1)
 print('[DONE]',state,flush=True)
 return int(any(state[n] for n in names))
if __name__=='__main__':raise SystemExit(main())
