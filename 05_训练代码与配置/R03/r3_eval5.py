"""Development-only evaluation for vetted candidates. No open-ended manifest or test inputs."""
from pathlib import Path as P
import torch,json,re,time,sys,argparse,hashlib
from collections import Counter
import r3_cand5 as cand
sp=cand.sp
ac=sp.ac
import r3_status
r3_status.enable(sp.m)
sp.m.STATUSES=(*sp.m.STATUSES,'partial')
m=sp.m
def aggregates(records):
 rows={k:m.read_file(f) for k,f in records.items()}
 ids=m.check_pairs(rows);scores={k:{i:m.score(q[i]) for i in ids} for k,q in rows.items()}
 terms=('errors','delete','insert','drop6','sentence_miss','neg_miss','neg_extra','number_miss','number_extra','correction_miss','fact_miss','approx_miss','echo','failed')
 summary=dict(size=len(ids),seen='official_train_normalized',models={},paired={},hashes={k:ac.digest(f) for k,f in records.items()})
 groups=sorted(set(rows['new'][i]['group'] for i in ids))
 for k,v in rows.items():
  s=scores[k]
  pools=m.make_sets(ids,v)
  for g in groups:pools['without/'+g]=[i for i in ids if v[i]['group']!=g]
  pools['short_lex']=[i for i in ids if v[i]['group']=='yubao_sentence' and 0<len(m.norm(v[i]['ref']))<=4]
  pools['long_audio']=[i for i in ids if v[i]['sec']>8]
  overall=m.aggregate(ids,v,s,True);aggs={}
  for h,q in pools.items():
   if not q:continue
   z=m.aggregate(q,v,s)
   z['phrase']=dict(n=len(q),exact=sum(m.norm(v[i]['ref'])==m.norm(v[i]['hyp']) for i in q),contains=sum(bool(m.norm(v[i]['ref'])) and m.norm(v[i]['ref']) in m.norm(v[i]['hyp']) for i in q))
   aggs[h]=z
  summary['models'][k]=dict(overall=overall,subsets=aggs)
  print('[METRICS]',k,round(overall['rates']['cer'],6),[overall['counts'][n] for n in terms],flush=True)
 for old in records:
  if old=='new':continue
  z=m.paired(ids,'new',old,rows,scores,500,3512)
  macro={}
  for name,(num,den) in m.RATES.items():
   d=[]
   for g in groups:
    sel=[i for i in ids if rows['new'][i]['group']==g]
    n=sum(scores['new'][i][den] for i in sel)
    if n:d.append(sum(scores['new'][i][num]-scores[old][i][num] for i in sel)/n)
   macro[name]=dict(sources=len(d),equal_mean=sum(d)/len(d) if d else None,improved=sum(x<0 for x in d),regressed=sum(x>0 for x in d))
  summary['paired']['new_minus_'+old]=z
  summary.setdefault('macro',{})[old]=macro
 return summary
def one(kind,name,step,eligible):
 assert re.fullmatch(r'(R03_[EF][a-zA-Z0-9_]+|v51|base|r02|vguard|bcontrol|vcontrol)',name)
 assert re.fullmatch(r'best|latest|[0-9]+',str(step))
 path=P('runs')/('R03_c_'+kind+'_'+name+'_'+str(step))
 path.mkdir(exist_ok=True,mode=0o700)
 target=path/'pred.jsonl'
 binding=dict(model=cand.describe(name,step),ids=sp.seal([r['id'] for r in eligible]),scope=kind,partition=sp.guard.PARTITION,driver=ac.digest(__file__),split=ac.digest(sp.__file__),device=torch.cuda.get_device_name(0))
 if target.exists():assert (path/'binding.json').is_file()
 sp.bind(path/'binding.json',binding)
 start=time.time()
 if (path/'completed.json').exists():
  assert ac.read(path/'completed.json')['sha256']==ac.digest(target)
  sp.predicted(target,eligible,'batch')
 else:
  print('[CANDIDATE]',name,step,sp.seal(binding),flush=True)
  model=cand.factory(name,step)
  sp.execute(model,eligible,'batch',target)
  del model;torch.cuda.empty_cache()
  ac.write(path/'completed.json',dict(sha256=ac.digest(target),ts=time.time(),last_session=time.time()-start))
 return target
def main():
 assert __debug__
 p=argparse.ArgumentParser()
 p.add_argument('--scope',choices=('dev1',),required=True)
 p.add_argument('--tag',required=True);p.add_argument('--step',default='best');p.add_argument('--ref',action='append',default=[])
 p.add_argument('--out',required=True)
 a=p.parse_args()
 out=P(a.out)
 assert out.parent==P('runs') and out.name.startswith('R03_') and not (out/'summary.json').exists()
 out.mkdir(mode=0o700,exist_ok=True)
 cfg=dict(args=vars(a),driver=ac.digest(__file__),split=ac.digest(sp.__file__),metric=ac.digest(m.__file__),partition=sp.guard.PARTITION)
 sp.bind(out/'input.json',cfg)
 items=sp.subset(a.scope)
 if a.scope=='dev1':
  files={k:P(f) for k,f in {'v51':'runs/R02_mid/v51.jsonl','base':'runs/R02_mid/base.jsonl','r02':'runs/R02_lastdev/release.jsonl'}.items()}
 else:files={k:one(a.scope,k,'best',items) for k in ('r02','v51','base')}
 files['new']=one(a.scope,a.tag,a.step,items)
 for other in a.ref:
  parts=other.split('@');assert len(parts)<=2
  tag=parts[0];step=parts[1] if len(parts)>1 else 'best'
  assert tag not in files
  if a.scope=='dev1' and tag in ('R03_E0','R03_E1','R03_E4','R03_E2','R03_E3') and step in ('best','1280','4000') and (P('runs')/(tag+'_dev_'+step)/'summary.json').is_file():
   root=P('runs')/(tag+'_dev_'+step);files[tag]=root/'new.jsonl'
   assert ac.read(root/'binding.json')['model']==cand.checkpoint(tag,step)[1]
   assert ac.digest(files[tag])==ac.read(root/'summary.json')['hashes']['new']
  else:files[tag]=one(a.scope,tag,step,items)
 # Reuse only dev1 public-comparison manifests; ensure every item agrees.
 ids={x['id']:x for x in items}
 for path in files.values():
  for x in map(json.loads,path.open()):
   y=ids[x['id']]
   assert all(y[k]==x[k] for k in ('a','ref','group','sec','in_source_train'))
 # R02 dev1 seen previously counted actual exposures. Force shared official text flag.
 orig=m.read_file
 def aligned(f):
  q=orig(f)
  for k in q:q[k]['seen']=ids[k]['in_source_train']
  return q
 m.read_file=aligned
 try:summary=aggregates(files)
 finally:m.read_file=orig
 summary['inputs']=cfg
 ac.write(out/'summary.json',summary)
 print('[DONE]',a.scope,a.tag,a.step,len(ids))
if __name__=='__main__':main()
