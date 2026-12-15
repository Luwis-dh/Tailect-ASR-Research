"""N10, counterfactual number retention using permitted training inputs only.
X is a non-number utterance, Z is the exact same sample count of silence as B.
Each source member remains complete. No audio cropping or translation-label synthesis."""
from pathlib import Path as P
import sys,os,random,time,json,math,hashlib,collections,gc,socket
import numpy as np
import torch
import r3_cand5 as c
import R02_metrics as m
from r3_witness_run import read_approved
from r3_nsupport import setup
ac=c.ac;sp=c.sp
OUT=P('runs/R03_N10')
PLAN=['A','B','X','AB','BA','AX','XA','ABA','AXA','AZA']
SPEC={'E3':'1280','EC0':'512','F2':'1280'}
def draw():
 stats,allow,meta=setup()
 rows={i:(p,t) for i,src,p,t in read_approved(P.cwd(),'train') if src=='magic'}
 pool=collections.defaultdict(list);negative=collections.defaultdict(list)
 for i in sorted(allow):pool[meta[i-1][5]].append(i)
 for i,(p,t) in rows.items():
  v=meta[i-1]
  if v[5] in pool and not stats[i][0] and t.strip().endswith(('。','？','！','!','?')) and 1.4<v[2]<=7.5 and 1.9<len(m.norm(t))/v[2]<6.35:negative[v[5]].append(i)
 rng=random.Random(171217)
 speakers=sorted(pool);rng.shuffle(speakers)
 groups=[];texts=set()
 for who in speakers:
  candidates=sorted(pool[who]);rng.shuffle(candidates)
  seq=None
  for a in candidates:
   if meta[a-1][4] in texts:continue
   for b in candidates:
    if allow[a][0]==allow[b][0] or meta[b-1][4] in texts:continue
    ok=[x for x in negative[who]if abs(meta[x-1][2]-meta[b-1][2])<=.35 and meta[x-1][4] not in texts]
    if not ok:continue
    x=min(ok,key=lambda i:abs(meta[i-1][2]-meta[b-1][2]))
    seq=[a,b,x];break
   if seq:break
  if not seq:continue
  texts.update(meta[i-1][4]for i in seq)
  groups.append(seq)
  if len(groups)==96:break
 assert len(groups)==96 and len(texts)==288
 assert len({meta[q[0]-1][5]for q in groups})==len(groups)
 gap=[80,150,240,390]*24;rng.shuffle(gap)
 proof=dict(n=len(groups),speakers=len(groups),distinct_texts=len(texts),design=sp.seal([groups,gap]),max_dt=max(abs(meta[b-1][2]-meta[x-1][2])for a,b,x in groups),
   same_unit=sum(allow[a][1]==allow[b][1]for a,b,x in groups),stages=PLAN,seed=171217,
   code=ac.digest(__file__),parent=ac.digest('r3_nsupport.py'),training=ac.digest('runs/R02_audit/train.ids'))
 sp.bind(OUT/'groups_private.json',dict(ids=groups,gap=gap))
 sp.bind(OUT/'design.json',proof)
 return rows,groups,gap,stats,proof
def signals(groups,gap,rows,stats):
 output={}
 for j,ids in enumerate(groups):
  x={k:np.asarray(ac.read_audio(str(rows[i][0])),dtype='float32') for k,i in zip('ABX',ids)}
  x['Z']=np.zeros_like(x['B']);zeros=np.zeros(gap[j]*16,np.float32)
  truth={k:stats[i]for k,i in zip('ABX',ids)};truth['Z']=([],[])
  for cond in PLAN:
   wave=np.concatenate([piece for k in cond for piece in (x[k],zeros)][:-1])
   assert 0<len(wave)<=25*16000 and np.isfinite(wave).all()
   nums,facts=([item for k in cond for item in truth[k][f]]for f in (0,1))
   assert len(nums)==len(facts)==sum(k in 'AB'for k in cond)
   output[j,cond]=(wave,nums,facts)
  assert output[j,'ABA'][0].shape==output[j,'AZA'][0].shape
 return output
def measure(want,facts,ans):
 nums,units=m.numbers(ans['hyp'])
 exact=ans['status']=='ok' and nums==want
 covered=m.lcs_size(want,nums)
 return dict(value=int(exact),unit=int(exact and facts==units),failed=int(ans['status']!='ok'),
  missing=len(want)-covered,extra=len(nums)-covered,order_only=int(nums!=want and collections.Counter(nums)==collections.Counter(want)),delay=int(bool(ans.get('first_stop'))))
def summarize(arr):
 assert len(arr)==96
 def group(js):
  z=dict(n=len(js))
  z['conditions']={k:{t:sum(arr[i][k][t] for i in js)for t in arr[0][k]}for k in PLAN}
  return z
 def detected(q):
  return all(q[k]['unit'] for k in ('A','B','X'))
 idx=[i for i,q in enumerate(arr) if detected(q)]
 controls=[i for i in idx if all(arr[i][k]['unit']for k in ('AX','XA','AXA','AZA'))]
 loss=[i for i in controls if not all(arr[i][k]['value']for k in ('AB','BA','ABA'))]
 spread={k:sum(not arr[i][k]['value']for i in controls)for k in ('AB','BA','ABA')}
 return dict(all=group(range(len(arr))),solo_ok=group(idx),controls_ok=group(controls),loss_ids=loss,loss_by_condition=spread,signal=(len(controls)>=48 and len(loss)>=8 and sum(z>0 for z in spread.values())>=2))
def run():
 assert __debug__ and socket.gethostname()=='autodl-container-d9d74196c3-fc583f1c'
 assert P.cwd()==P('/root/autodl-tmp/tt_asr_R01')
 os.umask(0o077)
 OUT.mkdir(exist_ok=True)
 rows,groups,gap,stats,proof=draw()
 if sys.argv[1]=='design':print('[GROUPS]',proof);return
 assert sys.argv[1]=='run' and not (OUT/'summary.json').exists()
 signals_by_key=signals(groups,gap,rows,stats)
 keys=sorted(signals_by_key,key=lambda key:(len(signals_by_key[key][0]),key))
 binding=dict(plan=proof,weights={k:sp.seal(c.describe('R03_'+k,step))for k,step in SPEC.items()},policy=ac.digest('policy.json'),driver=ac.digest('r3_stream.py'))
 sp.bind(OUT/'binding.json',binding)
 ans={}
 for tag,step in SPEC.items():
  dst=OUT/(tag+'.json')
  if dst.is_file():ans[tag]=ac.read(dst);continue
  start=time.monotonic()
  model=c.factory('R03_'+tag,step)
  result=[{}for _ in groups]
  for j in range(0,len(keys),12):
   ks=keys[j:j+12]
   out=model.recognize([signals_by_key[k][0] for k in ks],diagnostic=True)
   assert len(out)==len(ks)
   for k,v in zip(ks,out):
    i,cond=k
    result[i][cond]=measure(*signals_by_key[k][1:],v)
   ac.write(OUT/'progress.json',dict(ts=time.time(),tag=tag,step=j+len(ks),total=len(keys)))
  ans[tag]=summarize(result)
  ans[tag].update(seconds=time.monotonic()-start,raw=sp.seal(result))
  sp.bind(OUT/(tag+'_counts.json'),result);sp.bind(dst,ans[tag])
  print('[COMPLETE]',tag,ans[tag]['controls_ok']['n'],len(ans[tag]['loss_ids']),flush=True)
  del model;gc.collect();torch.cuda.empty_cache()
 sp.bind(OUT/'summary.json',dict(models=ans,design=proof,binding=ac.digest(OUT/'binding.json')))
if __name__=='__main__':run()
