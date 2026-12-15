"""Evaluate R05 acoustic probes on fixed 70×10 outputs. Labels are model-assisted blind phonetic readings, not native gold."""
from draw import *
import argparse
from math import isfinite
def group(rows,scores,loc,decision,key):
 ids=np.array([z['ix'] for z in rows])
 if not len(ids):return {}
 v=scores[ids]
 pred=decision[ids] if decision is not None else np.zeros(len(ids),dtype=bool)
 truth=np.array([z[key] for z in rows],dtype=bool)
 n=int(sum(truth));p=int(sum(pred));tp=int(sum(truth&pred))
 order=np.argsort(-v,kind='stable')
 # Equal-score groups share threshold precision.
 ss=v[order];yy=truth[order]
 group_end=np.r_[np.diff(ss)!=0,True]
 cumulative=yy.cumsum()[group_end];delta=np.diff(np.r_[0,cumulative])
 ap=float(np.sum(delta*cumulative/(np.arange(1,len(yy)+1)[group_end]))/n) if n else None
 r=dict(n=len(ids),positives=n,ap=ap,h1=int(yy[:1].sum()),h3=int(yy[:3].sum()),h10=int(yy[:10].sum()))
 if decision is not None:r.update(calls=p,tp=tp,fp=p-tp,fn=n-tp)
 if loc is not None and key!='semantic' and n:
  ok=[];iou=[];examples=[]
  for z,j,k in zip(rows,pred,truth):
   if not k:continue
   a,b=z['span'];f,e=loc[z['ix']]
   l=f/13;h=(e+1)/13
   hit=(a-.25<=(l+h)/2<=b+.25) and 0<=f<=e
   ok.append(bool(hit));iou.append(float(max(0,min(b,h)-max(a,l))/(max(b,h)-min(a,l))))
   examples.append(dict(id=z['id'],sp=z['sp'],score=float(scores[z['ix']]),call=bool(j),span=z['span'],pred=[round(float(l),3),round(float(h),3)],ok=bool(hit)))
  r.update(center=sum(ok),mean_iou=float(np.mean(iou)),examples=examples)
 return r
def evaluate(method,th=None):
 assert sha((D/'gold.jsonl').read_bytes())=='34ece7a7e0d1afc42fc99fa24d9da42183d815fbb35080d773e6b5821a3764a8'
 assert sha((D/'inputs.jsonl').read_bytes())=='4b58365570b1cb193500f6a0d342f36d5abffef98159df61f5d7390e3f3993ec'
 assert sha((D/'queries.jsonl').read_bytes())=='38b2a3dcc0d989c07f5d4b9635998a319454f495a8a03403825f8bea187e5fae'
 inp=[z['id'] for z in load(D/'inputs.jsonl')];q=[z['id'] for z in load(D/'queries.jsonl')]
 a=load(D/'gold.jsonl')
 for z in a:z['ix']=inp.index(z['id'])
 if method=='self':
  scores=np.array([[int(next(z['form'] for z in a if z['q']==k and z['id']==i)) for k in q] for i in inp],float)
  loc=None;th=.5
 else:
  p=D.parent/('mine.'+method+'.npy');l=D.parent/('mine.'+method+'.loc.npy')
  scores=np.load(p).astype(float);loc=np.load(l) if l.exists() else None
  assert scores.shape==(70,10)
  assert loc is None or loc.shape==(70,10,2)
  assert not np.isnan(scores).any()
  scores=np.clip(scores,-1e20,1e20)
 output={'method':method,'threshold':th,'score_hash':sha(p.read_bytes()) if method!='self' else None,'loc_hash':sha(l.read_bytes()) if loc is not None else None,'groups':{}}
 masks={'raw':lambda z:True,'primary':lambda z:not z['qseen'] and z['id'] not in ('M055','M086'),'new_voice':lambda z:not z['qseen'] and z['seen_sp']==False and z['id'] not in ('M055','M086'),'new_longer':lambda z:not z['qseen'] and z['mode']=='new' and z['seen_sp']==False and z['id'] not in ('M055','M086'),'unknown':lambda z:not z['qseen'] and z['seen_sp']==None,'hard':lambda z:not z['qseen'] and z['hard']}
 for name,mask in masks.items():
  layers={}
  for key in ('form','semantic','joint'):
   out={}
   for j,k in enumerate(q):
    rows=[z for z in a if mask(z) and z['q']==k and (key=='semantic' or not z['ambiguous'])]
    if not rows:continue
    decision=(scores[:,j]>=th) if th is not None else None
    out[k]=group(rows,scores[:,j],loc[:,j,:] if loc is not None else None,decision,key)
   eligible=[z for z in out.values() if z.get('ap')!=None]
   summary={h:sum(z.get(h,0) for z in out.values()) for h in ('n','positives','h1','h3','h10','center','calls','tp','fp','fn')}
   summary.update(active=len(eligible),map=float(np.mean([z['ap'] for z in eligible])) if eligible else None)
   layers[key]=dict(summary=summary,queries=out)
  output['groups'][name]=layers
 if method=='self':assert output['groups']['primary']['form']['summary']['map']==1.0
 else:
  outpath=D/('result.'+method+'.json')
  outpath.write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False))
 for label in ('primary','new_voice','unknown','hard'): print(method,label,output['groups'][label]['form']['summary'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('method',nargs='+');p.add_argument('--threshold',type=float)
 a=p.parse_args()
 for m in a.method:
  assert re.fullmatch('[A-Za-z0-9_.-]+',m)
  evaluate(m,a.threshold)
