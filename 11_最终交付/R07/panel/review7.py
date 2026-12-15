"""Independent R07 read-out. Neither alters original predictions nor updates models. Only fresh and foil allowed."""
from score7 import *
def readset(part):
 assert part in ('fresh','foil')
 g=rows(D/(part+'.gold.jsonl'))
 ids=[z['id'] for z in g];plan=mk(g)
 layout={k:Path('R07')/(part+'.'+k+'.jsonl') for k in ['V51','R06','R07']}
 assert all(path.is_file() for path in layout.values())
 source={k:rows(path) for k,path in layout.items()}
 hy={}
 for k,j in source.items():
  by={z['id']:norm(z['text']) for z in j}
  assert len(by)==len(j)==len(g) and set(by)==set(ids),k
  hy[k]=[by[u] for u in ids]
 state={k:this(g,plan,y) for k,y in hy.items()}
 return g,plan,hy,state,layout,source
def run(part):
 g,plan,hy,state,layout,source=readset(part)
 out=dict(part=part,files={k:sha(f) for k,f in layout.items()},status={k:Counter(r.get('status','missing') for r in j) for k,j in source.items()},summary={},delta={})
 choices={'all':list(range(len(g)))}
 for f in ('cohort','source','target'):
  for k in sorted(set(z.get(f) for z in g if z.get(f)!=None)):choices[f+'/'+k]=[i for i,z in enumerate(g) if z.get(f)==k]
 choices['absent']=[i for i,z in enumerate(g) if z['cohort'] in ['contrast','neighbor','dtw']]
 choices['confuse_time']=[i for i,z in enumerate(g) if z['target'] in ('今天','今年','明天','去年') and z['cohort']=='contrast']
 choices['meaning_ambiguous']=[i for i,z in enumerate(g) if z.get('risk')]
 for base in ('V51','R06'):
  methods=[k+'='+str(layout[k]) for k in ('V51','R06','R07') if k==base or k=='R07' or (k=='R06' and base=='V51')]
  score=result7(part,methods)
  json7('review7.'+part+'.vs'+base+'.detail.json',score)
  for k,rec in score['models'].items():
   assert rec['file']==out['files'][k]
   s=rec['scan64']
   if base=='V51':
    out['summary'][k]=dict(cer=rec['groups']['all'],old=rec['keyword']['solo']['hit'],perword=s['words'],all=s['all'],cohort=s['cohort'],source=s['source'])
   if k!='R07':continue
   delta=out['delta'][base]=dict(areas={},paired=s['paired'],changes={},perword=s['words'],cer=rec['groups']['all'])
   for family,ii in choices.items():
    if not ii:continue
    b=state[base];c=state[k]
    q=table(g,plan,b,c,ii)
    if family=='all':
     assert all(q[n]==s['all'][n] for n in q)
     independent=[L.distance(g[i]['ref'],hy[k][i]) for i in ii]
     assert sum(independent)==rec['groups']['all']['errors']==q['err']
    q.update(changed=sum(hy[k][i]!=hy[base][i] for i in ii),untouched=sum(hy[k][i]==hy[base][i] for i in ii))
    q['old_extended']=sum(len(b[i]['extended']) for i in ii)
    q['old_extra']=sum(len(b[i]['extra']) for i in ii)
    q['old_targeted']=sum(len(b[i]['targeted']) for i in ii)
    q['old_err']=sum(b[i]['err'] for i in ii)
    for category in ('word','speaker'):
     net=Counter();pairs=Counter()
     for i in ii:
      for w in plan[i]['eligible']:
       label=w if category=='word' else g[i]['group']
       net[label]+=int(w in c[i]['extended'])-int(w in b[i]['extended'])
       pairs[label]+=1
     q[category]=dict(n=len(pairs),up=sum(x>0 for x in net.values()),down=sum(x<0 for x in net.values()),equal=sum(x==0 for x in net.values()),macro_delta=round(sum(net[a]/n for a,n in pairs.items())/len(pairs),7) if pairs else None)
    if family=='all' or family.startswith('cohort/'):
     q['cer_ci']=bootstrap([g[i]['group'] for i in ii],[b[i]['err'] for i in ii],[c[i]['err'] for i in ii],[len(g[i]['ref']) for i in ii],'CER')
    delta['areas'][family]=q
   print('[delta]',part,base,flush=True)
   for name,z in delta['areas'].items():
    if name=='all' or name.startswith('cohort/'):
     print(name,z['n'],z['old_extended'],z['extended'],z['eligibleN'],'exp+/-',z['extended_added'],z['extended_lost'],'extra+/-',z['extra_added'],z['extra_lost'],'traps',z['old_targeted'],z['targeted'],z['targetN'],'cer+/-',z['added_errors'],z['reduced_errors'],'word+/-',z['word']['up'],z['word']['down'],'speaker+/-',z['speaker']['up'],z['speaker']['down'],flush=True)
   print('[terms]',{w:(z.get('extended_added',0),z.get('extended_lost',0)) for w,z in s['words'].items() if z.get('extended_added') or z.get('extended_lost')})
 json7('review7.'+part+'.json',out)
 print('[END]',sha(D/('review7.'+part+'.json')),flush=True)
if __name__=='__main__':run(sys.argv[1])
