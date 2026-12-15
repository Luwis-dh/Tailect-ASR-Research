"""Diagnostic replay, intentionally post hoc. Separate sound-only page and private key. No evaluation fields changed."""
from review7 import *
from hear7 import allowed,pack
def pair7(idx,v,r):
 p=[dict(name='V5.1',text=v),dict(name='R07',text=r)]
 return p if int(h('blindAB7'+idx),16)%2 else p[::-1]
def run(part):
 assert part in ('fresh','foil')
 g,plan,hy,state,layout,source=readset(part)
 files=json.load(open(D/('review7.'+part+'.json')))['files']
 assert all(files[k]==sha(p) for k,p in layout.items())
 audio={z['id']:z['audio'] for z in rows(D/(part+'.inputs.jsonl'))}
 enrol={r['ref']:r['audio'] for r in rows(P.parent/'learn.jsonl') if r['kind']=='word' and r['ref'] in SOLO}
 assert len(enrol)==64
 fixed=[r for r in rows(D/'blind7.key.jsonl') if r['part']==part]
 mapping={z['id']:j for j,z in enumerate(g)}
 initial=[]
 for z in fixed:
  i=mapping[z['id']]
  initial.append(dict(id=z['id'],ab=pair7(z['id'],hy['V51'][i],hy['R07'][i])))
 lines7('fixed7.'+part+'.private.jsonl',initial)
 b,c,r=state['V51'],state['R07'],state['R06']
 def reason(i):
  a,y=b[i],c[i]
  pos=plan[i]['eligible']
  if y['targeted']-a['targeted']:return 'bait_added',y['targeted']-a['targeted']
  if a['targeted']-y['targeted']:return 'bait_removed',a['targeted']-y['targeted']
  if y['extra']-a['extra']:return 'extra_added',y['extra']-a['extra']
  if y['extended']-a['extended']:return 'gain',y['extended']-a['extended']
  if a['extended']-y['extended']:return 'loss',a['extended']-y['extended']
  if a['extra']-y['extra']:return 'extra_removed',a['extra']-y['extra']
  if (a['strict']^y['strict'])&pos:return 'alias',(a['strict']^y['strict'])&pos
  if y['targeted']:return 'bait_kept',y['targeted']
  if y['extra']:return 'extra_kept',y['extra']
  if y['err']>a['err']:return 'worse',pos
  if y['err']<a['err']:return 'better',pos
  return 'lateral',pos
 pool=[]
 for i,z in enumerate(g):
  if not allowed(z) or z['sec']>8.1 or z['id'] in {f['id'] for f in fixed}:continue
  if any(re.search('电话|号码|微信|身份证|地址|账号|小区|街道|联系|[零〇一二三四五六七八九幺0-9]{5}',t) for t in [z['ref']]+[v[i] for v in hy.values()]):continue
  if hy['V51'][i]==hy['R07'][i]:continue
  group,words=reason(i)
  choice=set(words) or ({z['target']} if z.get('target') else set())
  if not choice:continue
  w=min(choice,key=lambda w:h('w7'+w+z['id']))
  pool.append((i,group,w))
 print('candidate',part,len(pool),Counter(x[1] for x in pool),flush=True)
 plan0=('gain gain loss alias extra_added extra_removed gain loss alias worse better lateral'.split() if part=='fresh' else 'bait_added bait_removed extra_added extra_removed loss gain alias worse'.split())
 seen=set();voices=set();words=set();selected=[];cohorts=Counter()
 for kind in plan0:
  def rank(item):
   i,tag,w=item;z=g[i];delta=c[i]['err']-b[i]['err']
   return (w in words,cohorts[z['cohort']],hy['R07'][i]==hy['R06'][i],delta>0 if tag=='gain' else delta<0 if tag=='loss' else False,z['sec']>6.5,len(z['ref'])<6,h('post7'+z['id']))
  opt=[it for it in pool if it[1]==kind and g[it[0]]['group'] not in voices and it[0] not in seen]
  if not opt:continue
  token=min(opt,key=rank)
  i,tag,w=token;voices.add(g[i]['group']);seen.add(i);words.add(w);selected.append(token);cohorts[g[i]['cohort']]+=1
 for _ in range(len(plan0)-len(selected)):
  counts=Counter(x[1] for x in selected)
  opt=[it for it in pool if g[it[0]]['group'] not in voices and it[0] not in seen]
  if not opt:break
  token=min(opt,key=lambda x:(x[1] in ('better','worse','lateral'),counts[x[1]],rank(x)))
  i,tag,w=token;voices.add(g[i]['group']);seen.add(i);words.add(w);selected.append(token);cohorts[g[i]['cohort']]+=1
 print('selected',len(selected),Counter(x[1] for x in selected),cohorts,flush=True)
 blind=[];key=[]
 for j,(i,cat,w) in enumerate(sorted(selected,key=lambda x:h('u7'+g[x[0]]['id'])),1):
  z=g[i];n=('F' if part=='fresh' else 'N')+('%02d'%j)
  blind.append(dict(number=n,word=pack(enrol[w]),utterance=pack(audio[z['id']])))
  key.append(dict(number=n,id=z['id'],part=part,word=w,cohort=z['cohort'],source=z['source'],lure=z['lure'],ref=z['ref'],category=cat,ab=pair7(z['id'],hy['V51'][i],hy['R07'][i]),r06=hy['R06'][i],delta=c[i]['err']-b[i]['err']))
 for suffix,data in [('private',blind),('key',key)]:
  name='post7.'+part+'.'+suffix+'.jsonl'
  lines7(name,data)
  print(name,(D/name).stat().st_size,sha(D/name),flush=True)
 print('fixed',sha(D/('fixed7.'+part+'.private.jsonl')))
if __name__=='__main__':run(sys.argv[1])
