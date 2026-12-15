"""V1. Full vs edge changes on development only. Never modifies training material."""
from pathlib import Path as P
import numpy as np, json, argparse, time, hashlib, collections
import r3_views as v, accept as ac, R02_metrics as m
methods=['whole','shift','gain_only','window','gain','pad','replicate']
def signal(x):
 t=v.variants(x)
 t['gain_only']=x*np.float32(min(5.,.75/max(.01,float(np.max(np.abs(x))))))
 t['replicate']=x
 return t
def score(rows,table):
 keys={k:0 for k in 'n target_chars'.split()}
 stats={k:collections.Counter() for k in methods+['consensus','complete_consensus','oracle_cer']}
 for r in rows:
  preds=table[r['id']]
  ref=m.norm(r['ref'])
  if not ref:continue
  keys['n']+=1;keys['target_chars']+=len(ref)
  norms={k:m.norm(v['hyp']) for k,v in preds.items()}
  def consensus(choices):
   return min(choices,key=lambda k:sum(ac.Lev.distance(norms[k],norms[z]) for z in choices))
  remaining={'consensus':consensus(methods[:-1]),'complete_consensus':consensus(methods[:3]),'oracle_cer':min(methods[:-1],key=lambda k:ac.Lev.distance(ref,norms[k]))}
  whole=norms['whole']
  d0=ac.Lev.distance(ref,whole)
  keys['any_contains']=keys.get('any_contains',0)+int(any(ref in norms[k] for k in methods[:-1]))
  for opt,s in stats.items():
   name=remaining.get(opt,opt)
   pred=preds[name];hyp=norms[name];d=ac.Lev.distance(ref,hyp)
   z=m.score(dict(ref=ref,hyp=pred['hyp'],status=pred['status']))
   s.update(dict(edit=d,delete=z['delete'],insert=z['insert'],changed=int(whole!=hyp),better=int(d<d0),worse=int(d>d0),contains=int(ref in hyp),exact=int(ref==hyp),added=int(ref in hyp and ref not in whole),lost=int(ref not in hyp and ref in whole),failed=z['failed'],blank=z['blank'],neg_miss=z['neg_miss'],neg_extra=z['neg_extra'],num_miss=z['number_miss'],num_extra=z['number_extra']))
 return dict(**keys,stats=stats)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--out',default='runs/R03_views_r02');ap.add_argument('--tag',default='release');ap.add_argument('--plan',action='store_true');a=ap.parse_args()
 assert __debug__
 rows=ac.roster('validation','dev',3600,480)
 assert len(rows)==487 and set(x['id'] for x in rows)==set(ac.read('runs/R02_mid/ids.json'))
 rows=[r for r in rows if r['sec']<=9]
 waves={r['id']:ac.read_audio(r['a']) for r in rows}
 assert all(len(x)<=9*v.SR for x in waves.values())
 flags={k:v.stats(x) for k,x in waves.items()}
 groups=collections.defaultdict(list)
 for r in rows:
  groups['all'].append(r)
  groups[r['group']].append(r)
  z=flags[r['id']]
  if z['short']:groups['trigger'].append(r)
  if z['ok']:groups['trim'].append(r)
  if r['group']=='yubao_sentence' and 0<len(m.norm(r['ref']))<=4:groups['lex'].append(r)
 print('[GROUPS]',{k:len(q) for k,q in groups.items()})
 if a.plan:return
 out=P(a.out);assert out.parent==P('runs') and out.name.startswith('R03_views_')
 out.mkdir(exist_ok=True)
 if a.tag=='release':
  ident=ac.digest(ac.DEP/'MODEL.json')
  model=ac.make(a.tag,3600,480)
 else:
  import r3_dev
  ident=r3_dev.checkpoint(a.tag)[1]
  model=r3_dev.factory(a.tag)
 config=dict(hashes={s:ac.digest(s) for s in [__file__,v.__file__,'engine.py','policy.json',m.__file__]},tag=a.tag,model=ident,ids=[x['id'] for x in rows])
 dest=out/'private.jsonl'
 if (out/'binding.json').exists():assert ac.read(out/'binding.json')==config
 else:
  assert not dest.exists()
  ac.write(out/'binding.json',config)
 table=collections.defaultdict(dict)
 if dest.exists():
  for s in map(json.loads,dest.open()):
   assert s['name'] not in table[s['id']]
   table[s['id']][s['name']]=s['result']
 begin=time.monotonic()
 total=len(rows)*len(methods);done=sum(map(len,table.values()))
 with dest.open('a') as f:
  for name in methods:
   order=sorted(waves,key=lambda k:len(waves[k]),reverse=(name=='replicate'))
   order=[k for k in order if name not in table[k]]
   for i in range(0,len(order),32):
    ids=order[i:i+32];signals=[signal(waves[k])[name] for k in ids]
    results=model.recognize(signals)
    for k,result in zip(ids,results,strict=True):
     print(json.dumps(dict(id=k,name=name,result=result),ensure_ascii=False),file=f)
     table[k][name]=result
    done+=len(ids);f.flush()
    ac.write(out/'progress.json',dict(tag=name,ts=time.time(),done=done,total=total))
   print('[VIEW]',name,done,total,round(time.monotonic()-begin,2))
 assert done==total and set(table)==set(waves) and all(set(z)==set(methods) for z in table.values())
 sc={k:score(q,table) for k,q in groups.items()}
 ac.write(out/'summary.json',dict(version=1,tag=a.tag,model=ident,input_sha=ac.digest(out/'binding.json'),elapsed_last_session=time.monotonic()-begin,groups=sc))
 for k in ['all','lex']:
  print('[COMPARE]',k,[(name,s['edit'],s['changed'],s['added'],s['lost']) for name,s in sc[k]['stats'].items()])
if __name__=='__main__':main()
