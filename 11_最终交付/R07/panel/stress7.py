"""Post-challenge targeted distractors. Select only from unused nonphone transcripts with no new prediction access."""
from score7 import *
import soundfile as sf
RISK={
 '柚子':['油'],'水果':['暑假'],'去年':['昨天'],'苹果':['平局'],'小孩':['小女孩'],
 '今年':['近年来'],'老鼠':['老师'],'姐姐':['大家','大'],'帽子':['毛头','猫头','猫'],
}
def run():
 # Read only the prior gold metadata. No prior or current ASR outputs on the reserved clips.
 env=setup7()
 m,g,sp,learn,voice,full,tier=map(env.get,['m','g','sp','learn','voice','full','tier'])
 parts=['fresh','foil','cold','coldold']
 gold0=[]
 for p in parts:
  assert sha(D/(p+'.gold.jsonl'))==json.load(open(D/(p+'.json')))['files'][p+'.gold.jsonl']
  gold0.extend(rows(D/(p+'.gold.jsonl')))
 old_pcm={r['pcm'] for r in gold0};old_text={r['ref'] for r in gold0}
 oldcheck=near_check(old_text)
 candidates=defaultdict(list)
 for i in env['pools']['fresh']+env['pools']['seen']:
  _,s,d,p,t,*_=m[i]
  if s not in ('magic','scene','douyin','luyin','ttrjs') or p in old_pcm or t in old_text or i in full:continue
  for w,alts in RISK.items():
   v=next((z for z in alts if z in t),None)
   if not v or w in t or present(t,w,True) or (w in SOLO and w in possible(t)):continue
   if oldcheck(t):continue
   candidates[w].append((i,v))
 for w in RISK:
  print('available',w,len(candidates[w]),Counter(v for i,v in candidates[w]),flush=True)
 selected=[];pcm=set();texts=set()
 by=Counter();by_w=Counter();by_v=Counter();by_s=Counter()
 frozen={}
 def keep(i):
  _,s,d,p,t,*_=m[i]
  if p in pcm or t in texts:return False
  return not any(L.normalized_similarity(t,j)>=.8 or min(len(t),len(j))>=6 and (t in j or j in t) for j in texts)
 # Allocate the scarcest term first. Once one sentence is chosen, permanently discard its near duplicates.
 pool={k:list(v) for k,v in candidates.items()}
 for w in sorted(RISK,key=lambda z:(len(candidates[z]),z)):
  options=[(i,v) for i,v in pool.get(w,[]) if keep(i)]
  for _ in range(25):
   if not options:break
   def rank(x):
    i,v=x
    return (bool(by_v[w,v]),by_w[w,g[i]],g[i] in voice,by[g[i]],RISK[w].index(v),by_s[w,m[i][1]],h('r07stress'+w+str(i)))
   i,v=min(options,key=rank)
   _,s,d,p,t,*_=m[i]
   selected.append((i,w,v));pcm.add(p);texts.add(t)
   by[g[i]]+=1;by_w[w,g[i]]+=1;by_v[w,v]+=1;by_s[w,s]+=1
   options=[(j,u) for j,u in options if m[j][3] not in pcm and L.normalized_similarity(t,m[j][4])<.8 and not (min(len(t),len(m[j][4]))>=6 and (t in m[j][4] or m[j][4] in t))]
 print('picked',len(selected),Counter(w for i,w,v in selected),flush=True)
 audio,_,_=vocab()
 audio.update({offset+i:r['audio'] for i,r in enumerate(rows(Path('../tiantai_ready_1214/validation.jsonl')),1)})
 history={m[i][4] for i in full}|{norm(x['ref']) for x in env['extra']}|old_text
 allpcm={m[i][3] for i in full}|{x['pcm'] for x in env['extra']}|old_pcm
 gold=[];inputs=[]
 for i,w,v in sorted(selected,key=lambda item:h('s7ord'+str(item[0]))):
  _,s,d,p,t,*_=m[i]
  assert i not in full and t not in history and p not in allpcm and w not in t and v in t
  assert not process.extractOne(t,history,scorer=L.normalized_similarity,score_cutoff=.8)
  assert not any(min(len(t),len(j))>=6 and (t in j or j in t) for j in history)
  x,sr=sf.read(audio[i],dtype='float32',always_2d=True)
  assert sr==16000 and x.shape[1]==1 and hashlib.sha256(str((sr,x.shape)).encode()+x.tobytes()).hexdigest()==p
  idx='s'+h('r07stressinput'+str(i))[:20]
  gold.append(dict(id=idx,source=s,group=h(g[i])[:16],known=i in sp,seen_learn=g[i] in voice,ref=t,sec=d,pcm=p,target=w,lure=v,split='validation' if i>=offset else 'train'))
  inputs.append(dict(id=idx,audio=audio[i]))
 assert len({z['id'] for z in gold})==len({z['ref'] for z in gold})==len({z['pcm'] for z in gold})==len(selected)
 def describe(a):
  return dict(n=len(a),sec=round(sum(z['sec'] for z in a),3),sources=Counter(z['source'] for z in a),split=Counter(z['split'] for z in a),unseen=sum(not z['seen_learn'] for z in a),unique_people=len({z['group'] for z in a if z['known']}),unique_blocks=len({z['group'] for z in a if not z['known']}),lures=Counter(z['lure'] for z in a))
 summary=dict(all=describe(gold),per_term={w:dict(available=Counter(v for i,v in candidates[w]),**describe([z for z in gold if z['target']==w])) for w in RISK},prior_ids=len(full),prior_gold=len(gold0),prior_pcm=len(allpcm),prior_text=len(history),files={})
 for suffix,arr in [('gold',gold),('inputs',inputs)]:
  n='stress.'+suffix+'.jsonl';lines7(n,arr);summary['files'][n]=sha(D/n)
 json7('stress.json',summary)
 names=['stress7.py','pool7.py','score7.py','lock7.sha256','cold7.sha256','stress.gold.jsonl','stress.inputs.jsonl','stress.json']
 save7('stress.sha256',''.join(sha(D/n)+'  '+str(D/n)+'\n' for n in names).encode())
 print('summary',summary['all'])
 print('ready',sha(D/'stress.json'),sha(D/'stress.sha256'),flush=True)
if __name__=='__main__':run()
