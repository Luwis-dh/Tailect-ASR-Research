"""E3 short route pilot. All 487 existing dev1 rows. Rotating order, one request per method."""
import argparse,os,sys,time,json,random,collections,statistics,math,signal
from pathlib import Path as P
import numpy as np
import torch
import r3_cand4 as c
import r3_route as rt
ac=c.ac;sp=c.sp;m=sp.m
R=P('runs/R03_CV02');seed=517411
def rank(x,p):
 if not x:return None
 return sorted(x)[max(0,math.ceil(len(x)*p)-1)]
def agg(t):
 if not t:return {}
 n=len(t)
 v=[x['dt']for x in t]
 d=dict(n=n,seconds={str(k):rank(v,k)for k in (.50,.95,.99,1.)},total_s=sum(v),over_5=sum(x>=5 for x in v),over_10=sum(x>=10 for x in v),peak=max(x['mib']for x in t))
 for field in ['exact','novel','changed','fixed','broke','wins','losses','veto','tied','fallback','disagreement','eligible','attempts','any_check','any_retry']:
  d[field]=sum(x[field]for x in t)
 for field in t[0]['metric']:
  d[field]=sum(x['metric'][field]for x in t)
 d['choice']=dict(collections.Counter(x['choice']for x in t))
 d['status']=dict(collections.Counter(x['status']for x in t))
 return d
keys=['errors','chars','delete','insert','drop6','neg_miss','neg_extra','number_miss','number_extra','correction_miss','correction_extra','approx_miss','approx_extra','failed','blank','uncertain']
def score(r,host,mode,pack):
 y,info,elapsed,peak=pack[mode]
 base=pack['original'][0]
 ref=m.norm(r['ref']);h=m.norm(y['hyp']);b=m.norm(base['hyp'])
 value=m.score(dict(status=y['status'],ref=r['ref'],hyp=y['hyp']))
 old=rt.distance(b,ref);new=rt.distance(h,ref)
 return dict(status=y['status'],dt=elapsed,mib=peak,metric={k:int(value[k])for k in keys},
    exact=int(h==ref),novel=int(h not in [m.norm(pack[k][0]['hyp'])for k in ('pre230','original')]),
    changed=int(h!=b),fixed=int(h==ref and ref!=b),broke=int(b==ref and ref!=h),wins=int(new<old),losses=int(new>old),
    any_check=any(info['reviews']),any_retry=any(info['repeated']),**{k:info[k]for k in ['veto','tied','fallback','disagreement','eligible','attempts','choice']})
def report(data):
 groups=collections.defaultdict(list);paired={}
 for x in data:
  for k in x['groups']:groups[k].append(x['results'])
 for q in ['pre230','same3','medoid']:
  baseline='original'
  p=[(r['results'][q],r['results'][baseline])for r in data]
  paired[q]=dict(worse={k:sum(a['metric'][k]>b['metric'][k] for a,b in p) for k in keys},better={k:sum(a['metric'][k]<b['metric'][k]for a,b in p)for k in keys})
 tab={g:{k:agg([u[k]for u in pool])for k in rt.ROUTES}for g,pool in groups.items()}
 a,b,med,same=[tab['all'][k]for k in rt.ROUTES]
 strict=['delete','drop6','neg_miss','neg_extra','number_miss','number_extra','approx_miss','correction_miss','blank','failed']
 tests=dict(same_aggregate=abs(same['errors']-a['errors'])<=20,
   same_output=same['changed']<=10, incremental=med['errors']<=min(b['errors'],a['errors'])-15,
   no_regression=all(med[k]<=a[k]for k in strict),
   beyond_read=(med['errors']-tab['src/magic']['medoid']['errors']<min(b['errors']-tab['src/magic']['pre230']['errors'],a['errors']-tab['src/magic']['original']['errors'])),
   cost=med['seconds']['0.95']<=a['seconds']['0.95']*1.4 and med['over_5']<=a['over_5'] and med['seconds']['1.0']<10)
 tails={}
 for k in rt.ROUTES:
  rankrow=lambda x:x['results'][k]['dt']
  longest=sorted(data,key=rankrow,reverse=True)
  tails[k]=[dict(index=x['idx'],seconds=x['seconds'],elapsed=rankrow(x),status=x['results'][k]['status'])for j,x in enumerate(longest)if j<6 or rankrow(x)>=5 or x['results'][k]['status']!='ok']
 return dict(pass_gate=all(tests.values()),tests=tests,groups=tab,paired=paired,tails=tails)
def deadline(sig,frame):
 raise TimeoutError('external single request observation expired')
def run():
 assert __debug__ and ac.digest(sp.PART/'dev1.ids')=='16673f12e304d78c346184f20a5804e7d5cc4f4417a6575f392df15cdcab67d8'
 os.umask(0o077);R.mkdir(mode=0o700,exist_ok=True)
 rows=sp.subset('dev1');assert len(rows)==487
 rng=random.Random(seed);rng.shuffle(rows)
 names=list(rt.ROUTES);rng.shuffle(names)
 stamp=dict(seed=seed,order=names,roster=sp.seal([x['id']for x in rows]),driver=ac.digest(__file__),routing=ac.digest(rt.__file__),
            identity=c.describe('R03_E3','1280'),deadline=20)
 sp.bind(R/'design.json',stamp)
 path=R/'numbers.jsonl'
 history=[json.loads(s)for s in path.read_text().splitlines()]if path.exists()else []
 assert [x['idx']for x in history]==list(range(len(history)))
 t=time.monotonic();model=c.factory('R03_E3','1280');load=time.monotonic()-t
 signal.signal(signal.SIGALRM,deadline)
 warm=ac.read_audio(next(x['a']for x in rows if x['id']=='validation-4095'))
 for k in names:rt.request(model,warm,k)
 with (R/'sessions.jsonl').open('a')as f:print(json.dumps(dict(ts=time.time(),load=load,resume=len(history))),file=f)
 for i in range(len(history),len(rows)):
  row=rows[i];x=ac.read_audio(row['a']);out={}
  for step in range(4):
   k=names[(i+step)%4];torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
   signal.alarm(20)
   try:
    y,z=rt.request(model,x,k);torch.cuda.synchronize()
   except BaseException as err:
    with (R/'errors.jsonl').open('a')as f:print(json.dumps(dict(ts=time.time(),index=i,mode=k,error=type(err).__name__,elapsed=time.monotonic()-start)),file=f)
    raise
   finally:signal.alarm(0)
   out[k]=(y,z,time.monotonic()-start,int(torch.cuda.max_memory_allocated()/2**20))
  gs=['all','src/'+row['group'],'eligible' if out['medoid'][1]['eligible']else 'unchanged_route']
  if row['group']=='yubao_sentence' and 0<len(m.norm(row['ref']))<=4:gs.append('lex')
  z=dict(groups=gs,idx=i,seconds=row['sec'],results={k:score(row,i,k,out) for k in rt.ROUTES})
  with path.open('a')as f:print(json.dumps(z,ensure_ascii=False,separators=(',',':')),file=f)
  history.append(z)
  if i%4==0 or i+1==len(rows):
   ac.write(R/'progress.json',dict(ts=time.time(),done=i+1,total=len(rows),tag='E3'))
   print('[CV02]',i+1,len(rows),flush=True)
 result=report(history)
 result.update(design=ac.digest(R/'design.json'),per_row=ac.digest(path),session_s=time.monotonic()-t,load=load)
 ac.write(R/'summary.json',result)
 print('[GATE]',result['tests'])
def test():
 rt.test()
 t=dict(hyp='三个',status='ok',tokens=2)
 _,z=rt.pick([t]);z.update(attempts=1,eligible=True)
 p={k:(t,z,1.,16)for k in rt.ROUTES}
 a=score(dict(ref='三个'),0,'original',p)
 d=report([dict(idx=0,seconds=2.,groups=['all','src/magic'],results={k:a for k in rt.ROUTES})])
 assert d['groups']['all']['medoid']['exact']==1 and not d['pass_gate']
 print('[CV02 PASS]')
if __name__=='__main__':
 if sys.argv[1:]==['--self-test']:test()
 else:assert not sys.argv[1:];run()
