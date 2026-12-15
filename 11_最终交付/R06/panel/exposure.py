"""CPU only. Check actual R06 training contacts after the three declared exclusions."""
from make import *
import numpy as np
import soundfile as sf
from scipy.signal import correlate
def wave(path):
 x,sr=sf.read(path,dtype='float32',always_2d=True);assert sr==16000 and x.shape[1]==1
 signal=hashlib.sha256(str((sr,x.shape)).encode()+x.tobytes()).hexdigest()
 return x[:,0]-x.mean(),signal
def corr(a,b):
 x,y=sorted([a,b],key=len)
 return float(np.abs(correlate(y,x,mode='full',method='fft')).max()/max(1.e-8,np.linalg.norm(x)*np.linalg.norm(y)))
def build():
 audio,train,q=vocab()
 ids0=set(map(int,open(P/'train.ids')))
 excluded={93063,82597,98279}
 assert '93063,98279,82597' in (P.parent/'data6.py').read_text()
 data={z['id']:z for z in rows(P.parent/'learn.jsonl') if z['id'] not in excluded}
 assert set(data)<=ids0
 print('learn',len(data),Counter(x['kind'] for x in data.values()))
 solo=set(json.load(open(P.parent/'solo.json')))
 for w in solo:
  a=[z for z in data.values() if w in z['ref']]
  assert len(a)==1 and a[0]['kind']=='word' and a[0]['ref']==w,w
 val=rows(Path('../tiantai_ready_1214/validation.jsonl'))
 m=json.load(open(V/'validation_private.json'))
 allaudio={**audio,**{1000000+i:v['audio'] for i,v in enumerate(val,1)}}
 allsp=speakers(allaudio,{**train,**{z[0]+1000000:z for z in m}})
 trainsp={allsp[i] for i in train if i in allsp};learnsp={allsp[i] for i in data if i in allsp}
 t={i:z['ref'] for i,z in data.items()};pcm={z['sha'] for z in data.values()}
 r05=set(map(int,open('R05/train.ids')))
 report=dict(learn=len(data),solo=len(solo),hashes={p:sha(P.parent/p) for p in ['learn.jsonl','data6.py','solo.json']})
 seenpcm=set();seenscript=set();oldsp=set()
 for part in ['dev','lock','general','transfer']:
  g=rows(P/(part+'.gold.jsonl'));a=rows(P/(part+'.inputs.jsonl'))
  stats=Counter();nearest=[]
  for r,z in zip(g,a):
   assert r['id']==z['id']
   i=int(r['id'].split('-')[1])+(1000000 if r['id'].startswith('validation-') else 0)
   assert i not in data
   s=r['ref']
   assert z['audio']==allaudio[i]
   actor=allsp.get(i)
   stats['R05_seen']+=i in r05
   stats['seen_learn_magic']+=actor in learnsp
   stats['seen_train_magic']+=actor in trainsp
   stats['unknown']+=actor is None
   stats['oldpanel_pcm']+=r['pcm'] in seenpcm
   stats['oldpanel_script']+=s in seenscript
   stats['oldpanel_magic']+=actor in oldsp
   stats['same_pcm']+=r['pcm'] in pcm
   assert r['pcm'] not in pcm
   ref,sim,k=process.extractOne(s,t,scorer=L.normalized_similarity)
   stats['near80']+=sim>=.8;stats['exact']+=sim==1
   other=[(j,v) for j,v in t.items() if len(s)>=6 and s in v or len(v)>=6 and v in s]
   stats['contains6']+=bool(other)
   y,hsh=wave(z['audio']);assert hsh==r['pcm']
   ids={k}|{j for j,v in other[:3]}
   cs=[]
   for j in ids:
    x,sm=wave(audio[j]);assert sm==data[j]['sha']
    cs.append(corr(x,y))
   stats['audio90']+=max(cs)>=.9
   stats['solo_events']+=len(solo&set(r['keywords']))
   stats['solo_rows']+=bool(solo&set(r['keywords']))
   nearest.append(dict(id=r['id'],near=round(sim,6),closest=k,contains6=len(other),corr=round(max(cs),5),actor_in_train=actor in trainsp,actor_in_learn=actor in learnsp))
  oldsp|={allsp[i] for i in {int(z['id'].split('-')[1])+(1000000 if z['id'].startswith('validation-') else 0) for z in g} if i in allsp}
  seenpcm.update(z['pcm'] for z in g);seenscript.update(z['ref'] for z in g)
  stats.update(n=len(a))
  report[part]=dict(stats,max_corr=max(z['corr'] for z in nearest),distinct_solo=len(solo&set().union(*(set(r['keywords']) for r in g))))
  lines(part+'.audit.jsonl',nearest);print(part,report[part],flush=True)
 dump('exposure.json',report)
if __name__=='__main__':build()
