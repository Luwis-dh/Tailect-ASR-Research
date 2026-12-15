"""Post-hoc diagnostic only. Count every failure, replay as a new single. Never alter official predictions."""
from accept import *
import statistics
out=P('runs/R02_post')
tags=['v51','base','release','vguard']
def short(x):
 return {'group':x['group'],'alias':metrics.alias(x['id']),'sec':x['sec'],'tokens':x['tokens'],'status':x['status'],'hyp_chars':len(metrics.norm(x['hyp'])),'has_marker':'[' in x['hyp'],'wall':round(x['group_wall'],4),'size':x['group_size'],'pause_check':sum(p.get('pause_check',0)>0 for p in x.get('pieces',[])),'used_parts':sum(p.get('used_parts',False) for p in x.get('pieces',[]))}
def compare():
 d=check()
 out.mkdir(exist_ok=True)
 full={};single={};issues=set();info={}
 for tag in tags:
  full[tag]={x['id']:x for x in map(json.loads,open('runs/R02_all/'+tag+'.jsonl'))}
  single[tag]={x['id']:x for x in map(json.loads,open('runs/R02_latency/'+tag+'.jsonl'))}
  assert len(full[tag])==6247 and len(single[tag])==108
  for k,x in full[tag].items():
   if x['status']!='ok' or not metrics.norm(x['hyp']) or x['tokens']>=192:issues.add(k)
  pairs=[(full[tag][k],v) for k,v in single[tag].items()]
  rates={'different_norm':sum(metrics.norm(x['hyp'])!=metrics.norm(y['hyp']) for x,y in pairs),
    'different_text':sum(x['hyp']!=y['hyp'] for x,y in pairs),
    'different_status':sum(x['status']!=y['status'] for x,y in pairs),
    'n':len(pairs)}
  checks=Counter()
  for k,x in full[tag].items():
   for f in ['check_incomplete','used_parts','pause_check','empty']:checks[f]+=int(any(p.get(f) for p in x.get('pieces',[])))
  info[tag]={'batch_single':rates,'check':dict(checks)}
 detail={metrics.alias(k):{tag:short(full[tag][k]) for tag in tags} for k in sorted(issues)}
 slowset=set()
 for tag in tags:slowset.update(sorted(single[tag],key=lambda x:single[tag][x]['elapsed'],reverse=True)[:5])
 tails={metrics.alias(k):{tag:short(single[tag][k]) for tag in tags} for k in sorted(slowset)}
 write(out/'paired.json',dict(counts=info,events=detail,tail=tails))
 print('[SIZES]',len(issues),info)
 if not issues:return
 rows=[full['base'][k] for k in sorted(issues)]
 # Only high priority events receive a post-hoc run if silence is prevalent.
 focus={k for k in issues if any(full[t][k]['status']!='ok' or full[t][k]['tokens']>=192 for t in tags)}
 rows=[x for x in rows if x['id'] in focus or len(rows)<=20]
 if not rows:return
 replay={}
 for tag in tags:
  model=make(tag,d['step'],d['extra'])
  path=out/(tag+'.jsonl')
  execute(model,rows,'single',path)
  replay[tag]=[short(x) for x in map(json.loads,path.open())]
  print('[REPLAY]',tag,[(v['alias'],v['status'],v['wall']) for v in replay[tag]][:10])
  del model;torch.cuda.empty_cache()
 write(out/'replay.json',replay)
if __name__=='__main__':compare()