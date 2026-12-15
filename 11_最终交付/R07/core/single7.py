"""Post-release single item consistency. Do not read target words, gold or filenames for selection."""
from active7 import *
def dig(t):return hashlib.sha256(norm(t).encode()).hexdigest()
def main():
 torch.set_num_threads(2)
 chosen=json.load(open(R/'active.json'))['records']
 sets={p:read(R/'panel'/(p+'.inputs.jsonl')) for p in ['fresh','foil','cold']}
 # Stable opaque ids across both panels.
 assert len({v['id'] for p in sets for v in sets[p]})==sum(map(len,sets.values()))
 for k in sys.argv[1:]:
  if k=='V51':e=engine.Engine(G/'model');e.cfg['pauses']=False
  else:e=Engine()
  expected={d['id']:d for d in chosen.get(k,[])}
  save=R/('one.'+k+'.jsonl')
  done={d['id'] for d in read(save)} if save.exists() else set()
  with save.open('a') as fd:
   for p in ['fresh','foil','cold']:
    if k=='only64' and p!='cold':continue
    if p=='cold' and k=='R07':e.configure(json.load(open(R/'cold.bank.json')))
    if p!='cold':batch={v['id']:v for v in read(R/(p+'.'+k+'.jsonl'))}
    start=time.time()
    for z in sets[p]:
     id=z['id']
     if id in done or (p!='cold' and id not in expected):continue
     assert set(z)=={'id','audio'}
     if p!='cold' and expected[id]['same']:
      t=batch[id]['text'];status=batch[id]['status'];how='same_hash'
     else:
      a,s,n,d=run(e,read_audio(z['audio']));t=a['text'];how='replay'
      assert n==d<=len(a['segments'])
      status='ok' if a['complete'] else 'partial'
     if p!='cold':assert dig(t)==expected[id]['hash'],(id,how)
     print(json.dumps(dict(id=id,part=p,text=t,status=status,how=how),ensure_ascii=False),file=fd,flush=True)
     done.add(id)
     if len(done)%50==0:print(k,p,len(done),round(time.time()-start,2))
    print('complete',k,p,len(done),round(time.time()-start,2))
  assert len(done)==(250 if k=='only64' else 381)
  del e
if __name__=='__main__':main()
