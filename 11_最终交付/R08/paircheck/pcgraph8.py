"""Count all maximum matchings on opened one-character-difference pairs. No result-based selection."""
from pcoldscore8 import *
from pcscope8 import lexicon
def graphsets(edges):
 # Enumerate maximum sets of pairwise-disjoint edges exactly. At most 19 edges.
 champion=[]
 def rec(i,used,selection):
  if i==len(edges):
   if not champion or len(selection)>len(champion[0]):champion.clear();champion.append(selection)
   elif len(selection)==len(champion[0]):champion.append(selection)
   return
  if champion and len(selection)+len(edges)-i<len(champion[0]):return
  e=edges[i]
  if not e.isdisjoint(used):rec(i+1,used,selection);return
  rec(i+1,used|e,selection+[i]);rec(i+1,used,selection)
 rec(0,set(),[])
 return champion
def connected(edges):
 components=[]
 for e in edges:
  merged=set(e)
  for f in components[:]:
   if not e.isdisjoint(f):components.remove(f);merged|=f
  components.append(merged)
 return sorted(map(len,components),reverse=True)
def run():
 assert digest(D/'private_old.json')=='1c4885a335d30886c4d2bf9d5f5d4fecd9589f52d42f81e20350fbf75d722bac'
 plans=json.loads((D/'private_old.json').read_text())
 get,_,_=sim();leg=lexicon();py=jsondata('models/outline8.json')
 out={}
 for label,oldset in plans.items():
  g,w,src,d,m=old(label)
  sel=[x for x in oldset['minimal'] if x['qa'] and x['qb']]
  assert 0<len(sel)<=19
  arcs=[];queries=[];voices=[];info=Counter()
  for x in sel:
   a,b=x['a'],x['b']
   qa=x['qa'];qb=x['qb']
   arcs.append({a,b})
   queries.append({('w',a),('w',b)}|{('q',i) for i in qa+qb})
   active={g[i]['group'] for i in qa+qb}
   info['same_query_group_possible']+=bool({g[i]['group'] for i in qa}&{g[i]['group'] for i in qb})
   if label=='proxy':
    active|={src[w[i]]['group'] for i in (a,b)}
    info['same_demo_group']+=src[w[a]]['group']==src[w[b]]['group']
   voices.append(queries[-1]|{('p',p) for p in active})
   h=[k for k in range(len(w[a])) if w[a][k]!=w[b][k]]
   assert len(h)==1
   k=h[0];c=w[a][k];t=w[b][k]
   info['dict_both']+=bool(leg(w[a]) and leg(w[b]))
   info['start']+=k==0;info['end']+=k+1==len(w[a])
   info['digits']+=bool(c in '零〇一二两三四五六七八九十百千万亿' or t in '零〇一二两三四五六七八九十百千万亿')
   info['signed']+=bool(c in '不未没无' or t in '不未没无')
   info['samePY']+=py.get(c,c)==py.get(t,t)
   val=get(c,t)
   if val is None:info['unknownAcoustic']+=1
   elif val>=.55 and get(c,t,1)>=.5:info['near']+=1
   elif val<=.2 and get(c,t,1)<=.20:info['far']+=1
   else:info['between']+=1
  chosen={'word':graphsets(arcs),'word_query':graphsets(queries)}
  if label=='proxy':chosen['word_query_voice']=graphsets(voices)
  body=dict(diagnostics=dict(info),components=connected(arcs),n=len(sel))
  body['maximum']={k:dict(size=len(s[0]),ties=len(s)) for k,s in chosen.items()}
  print('[GRAPH]',label,body)
  models={}
  for folder,name in PACKS:
   a=np.load(R/'training'/folder/label/(name+'.npz'),allow_pickle=False)
   assert a['qid'].tolist()==[str(t['id']) for t in g] and a['rid'].tolist()==w
   s=a['score'];v=[];u=[]
   for t in sel:
    i,j,qa,qb=t['a'],t['b'],t['qa'],t['qb']
    q1=(s[qa,i]>s[qa,j]).mean();q2=(s[qb,j]>s[qb,i]).mean()
    v.append(q1*q2);u.append((q1+q2)/2)
   model={}
   for k,combs in chosen.items():
    val=np.array([np.array(v)[h].mean() for h in combs]);u1=np.array([np.array(u)[h].mean() for h in combs])
    model[k]=dict(low=float(val.min()),mean=float(val.mean()),high=float(val.max()),single=float(u1.mean()))
   models[name]=model
   print('[MATCHING]',name,[round(z['mean'],4) for z in model.values()])
  body['models']=models;out[label]=body
 commit('components8.json',dict(scored=digest(D/'oldmetrics8.json'),source=digest(Path(__file__)),result=out))
if __name__=='__main__':run()

