from safe import *
from rapidfuzz.distance import Levenshtein as L
sys.path.insert(0,str(D/'natural'))
import score
from collections import Counter
def histories():
 h={}
 for k in ['v51','vcontrol','new']:
  h[k]={}
  for partition in ['dev2','lock']:
   f='F1' if k=='new' and partition=='dev2' else k
   p=D.parent/'runs'/('R03_reg_'+partition)/(f+'_batch.jsonl')
   h[k].update({z['id']:z for z in map(json.loads,open(p))})
 return h
def infer():
 dest=D/'verify.results'
 dest.mkdir(exist_ok=True)
 rows=score.load(D/'second.jsonl')
 h=histories()
 w=old().w
 spot,words=loadspot()
 m,chars=load('ep7.pt')
 db=pack(torch.load(D/'sounds.pt',weights_only=True))
 bank=torch.load(D/'reference.pt',weights_only=True)
 r=Safe.__new__(Safe);r.db=db;r.bank=bank
 torch.set_num_threads(1)
 start=time.time()
 rows.sort(key=lambda z:z['sec'])
 for j in range(0,len(rows),40):
  g=[z for z in rows[j:j+40] if not (dest/(z['id']+'.json')).exists()]
  if not g:continue
  xs=[read(z['audio']) for z in g]
  xx=features(w,xs)
  with torch.no_grad():
   for v,x,y in zip(g,xx,xs):
    i=v['id']
    a,b,o=[h[k][i] for k in ['vcontrol','new','v51']]
    assert all(z['a']==v['audio'] for z in (a,b,o))
    ok=a['status']==b['status']=='ok'
    # Matching word spots are needed only for the disagreement gate.
    if norm(a['hyp'])!=norm(b['hyp']) and ok:
     c=''.join(t for t,_,_ in decode(m,chars,x))
     logits,idx=spot(x[None].float())[0].max(0)
     hits={words[l]:(round(p,4),k) for l,(p,k) in enumerate(zip(logits.sigmoid().tolist(),idx.tolist())) if p>.45}
    else:c='';hits={}
    z=r.combine(a['hyp'],b['hyp'],c,[],hits,[],len(y)/16000,ok,y)
    vals=dict(id=i,orig=norm(o['hyp']),guard=norm(a['hyp']),f1=norm(b['hyp']),safe=norm(z['hyp']),ok=ok)
    p=dest/(i+'.json')
    p.with_suffix('.tmp').write_text(json.dumps(vals,ensure_ascii=False))
    os.replace(p.with_suffix('.tmp'),p)
  if j%400==0:print('[PROGRESS]',j,len(rows),round(time.time()-start,1))
 print('[DONE]',len(rows),round(time.time()-start,1))
def metrics():
 rows=score.load(D/'second.jsonl')
 words=json.load(open(D/'natural/targets.json'))
 out={}
 for z in rows:
  z.update(json.load(open(D/'verify.results'/(z['id']+'.json'))))
  z['truth']=score.filter_gold(z)
 for name,rs in [('all',rows),('phone',[z for z in rows if '110' in z['src']]),('other',[z for z in rows if '110' not in z['src']]),('negatives',[z for z in rows if not z['truth']])]:
  base=dict(n=len(rs),chars=sum(len(z['ref']) for z in rs),incomplete=sum(not z['ok'] for z in rs))
  out[name]=base
  keys=sorted(set(w for z in rs for w in z['truth']))
  pred={}
  for k in ('orig','guard','f1','safe'):
   stats=Counter()
   for z in rs:
    t=z['ref'];h=z[k];a=z['guard']
    e=L.distance(t,h);b=L.distance(t,a)
    m=score.testrow(z,h)
    stats.update(error=e,changed=a!=h,gain=e<b,loss=e>b,broke=b==0 and e>0,exact=e==0,unmatched=bool(m['unmatched_targets']),conf=bool(m['wrong_direction']))
    for label,syms in [('neg','不没无未别莫勿非甭'),('num','零一二三四五六七八九十百千万两0123456789')]:
     left,right=[Counter(c for c in x if c in syms) for x in [t,h]]
     stats[label+'miss']+=sum((left-right).values());stats[label+'add']+=sum((right-left).values())
   base[k]=dict(stats)
  for kind,subset in [('alltargets',keys),('yubao',[t for t in keys if words.get(t,{}).get('yubao')])]:
   if not subset:continue
   aa={k:np.array([[[z['truth'][t] for t in subset],[m['hits'][t] for t in subset]] for z in rs for m in [score.testrow(z,z[k])]]) for k in ['orig','guard','f1','safe']}
   base[kind]={k:score.stats(x) for k,x in aa.items()}
   # Bin rows without target events out of the bootstrap for bounded memory.
   sel=aa['guard'][:,0].sum(1)>0
   base[kind]['paired']=score.compare(aa['guard'][sel],aa['safe'][sel])
  if name=='all':base['changed_ids']=[z['id'] for z in rs if z['safe']!=z['guard'] and '110' not in z['src']]
 (D/'verify.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
 print('[METRIC]',out['all']['safe'],out['all']['yubao'])
if __name__=='__main__':
 if 'metrics' not in sys.argv:infer()
 metrics()
