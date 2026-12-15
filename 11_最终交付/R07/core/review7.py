"""Optional A/B review for the loopback listener. Never modifies either transcript.
Uses the V51 alternative already displayed and the R07 speech representation already computed.
"""
from compare7 import *
import hashlib,re
DIGEST='f3b0063708b8eac159232b065645ca514a13b76b29b9dfa4feb270ca4ec6f99d'
def norm(s):return ''.join(c.lower() for c in re.sub(r'\[[^\]]*\]|<[^>]*>','',s) if c.isalnum())
def support():
 file=R/'rivalscan.pt'
 with file.open('rb') as f:
  if hashlib.file_digest(f,'sha256').hexdigest()!=DIGEST:raise RuntimeError('辅助词音索引校验失败')
 return torch.load(file,map_location='cpu',weights_only=True)
def review(result,frames,router):
 if not any(t['used'] for t in result['hits']):return 0
 meta=support();keys=meta['keys'];terms=meta['terms']
 refs={w:k for w,k in zip(router.words,router.refs.cpu())}
 n=0
 for pieces,info in zip(frames,[t for t in result['segments'] if t['status']!='silent'],strict=True):
  base=info['start']
  x=pieces[0].float().cpu()
  a,b=norm(info['old_hyp']),norm(info['hyp'])
  if a==b:continue
  for hit in result['hits']:
   if not hit['used'] or not base-.0001<=hit['start']<info['end']:continue
   if hit['word'] not in b:continue
   center=round((hit['start']-base)*13)+6
   if hit['start']<=base+.002:center=round((hit['end']-base)*13)-8
   q=x[max(0,center-3):min(len(x),max(center,0)+4)]
   if not len(q):continue
   sim,idx=(q@keys.T).amax(0).max(0)
   old=terms[int(idx)];own=(q@refs[hit['word']]).max()
   if old not in a or old in b or float(sim)<.80 or float(sim-own)<.04:continue
   hit['reason']='近音分歧，请对照 V5.1 的「'+old+'」'
   n+=1
 return n
def checked(old,new,x):
 r=new.router;scan=r.duet.scan;frames=[]
 def track(h):
  v=scan(h);frames.append(v.detach());return v
 r.duet.scan=track
 try:result=compare(old,new,x)
 finally:r.duet.scan=scan
 before=json.dumps(result['segments'],ensure_ascii=False)
 result['review_count']=review(result,frames,r)
 assert before==json.dumps(result['segments'],ensure_ascii=False)
 return result
def main():
 start=time.time();x=read_audio(sys.argv[1])
 if not 0<len(x)<=16000*1800:raise ValueError('录音长度不在范围内')
 torch.set_num_threads(2)
 old=r3_stream.Engine(G/'model');new=Engine(json.loads(Path(sys.argv[3]).read_text()))
 result=checked(old,new,x)
 result.update(elapsed=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20)
 Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False))
if __name__=='__main__':
 with (R.parent/'R06/gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX);main()
