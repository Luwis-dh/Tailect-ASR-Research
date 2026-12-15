from combine import *
import scorefreq
def run(split,legacy=False):
 dev,_=truth('dev')
 y,g=truth(split)
 api=scorefreq if split=='freq' else score
 def path(k,s):return (D/'alt' if k.startswith('port_') else D)/(s+'.'+k+'.npy')
 args=[];rank={}
 if legacy:
  args=[k+'='+str(D/(split+'.'+k+'.jsonl')) for k in ['V51','F1','R04B']]
 else:
  d=mats(split)
  move=design({k:v if 'label' in k else np.roll(v,1,axis=1) for k,v in d.items()})
  for k in ['both','speech']:
   np.save(path('wrong'+k,split),apply(move[k],json.load(open(D/'calibration.json'))[k]))
 keys=['text','both','speech']
 if not legacy:keys+=['wrongspeech','wrongboth','port_avg_direct','port_avg_bridge','direct1e1400','context1e1400']
 if not legacy and split=='lock':keys+=['paired1700z','alignedmetric','cutmetric']
 for k in keys:
  f=path(k,split)
  ts=score.recommend(dev,np.load(path(k.removeprefix('wrong'),'dev')).astype(float))
  args.append(k+'='+str(f)+'@'+str(ts['0.01']))
  if k in ('text','both','speech') and not legacy:args.append(k+'5='+str(f)+'@'+str(ts['0.05']))
 dest=D/(split+('_legacy' if legacy else '_report'))
 api.score(split,dest,args)
 rep=json.load(open(dest/'summary.json'))
 if legacy:return
 rank={k:np.array(v['rank']['per_word_AP'],float) for k,v in rep['models'].items()}
 delta={}
 for k,b in [('both','text'),('speech','port_avg_direct'),('speech','wrongspeech'),('both','wrongboth'),('context1e1400','direct1e1400'),('alignedmetric','cutmetric')]:
  if k not in rank:continue
  a=rank[k]-rank[b];a=a[np.isfinite(a)]
  diff=np.random.default_rng(71).choice(a,size=(10000,len(a))).mean(1)
  delta[k+'-'+b]=dict(n=len(a),win=int((a>0).sum()),loss=int((a<0).sum()),delta=a.mean(),ci=np.quantile(diff,[.025,.975]).tolist())
 print(delta)
 (dest/'delta.json').write_text(json.dumps(delta,indent=2))
for s in sys.argv[1:]:run(s.removesuffix('+'),s.endswith('+'))
