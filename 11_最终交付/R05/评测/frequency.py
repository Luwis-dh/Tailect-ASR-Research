from create import *
def load(p):return list(map(json.loads,p.open()))
def run():
 os.umask(0o077)
 for name,digest in json.load(open(D/'hashes.json')).items():assert sha(D/name)==digest
 audio,meta,q=vocab();sp=speakers(audio,meta)
 groups=['dev','lock']
 def sid(g):return set(x['speaker'] for x in load(D/(g+'.gold.jsonl')))
 used={x['id'] for g in groups for s in ['gold','alternate','queries'] for x in load(D/f'{g}.{s}.jsonl')}
 used.update(map(int,open(D/'allowed.ids')))
 used.update(int(z['id'].split('-')[1]) for z in load(D.parent/'mine/m0.jsonl') if z['id'].startswith('train-'))
 old={''.join(c.lower() for c in z['ref'] if c.isalnum()) for f in ['natural/gold.jsonl','second.jsonl'] for z in load(D.parent.parent/'R04'/f)}
 scripts={meta[i][4] for i in used}|old
 hashes={meta[i][3] for i in used}
 names={g:[x['word'] for x in load(D/f'{g}.queries.jsonl')] for g in groups}
 out={};fdir=D/'frequency'
 fdir.mkdir(exist_ok=True)
 for g,tag,n in [('lock','freq',1500),('dev','freqdev',700)]:
  ppl=sid(g)
  eligible=[i for i in sp if h(sp[i])[:16] in ppl and i not in used and 1.3<=meta[i][2]<=14 and len(meta[i][4])>=6 and 1.1<=len(meta[i][4])/meta[i][2]<=7]
  rows=[];queue=[];info=Counter();seen=set()
  choices=sorted(eligible,key=lambda i:h('frequency-v1'+str(i)))
  refs=sorted(scripts)
  for start in range(0,len(choices),100):
   batch=choices[start:start+100]
   sims=process.cdist([meta[i][4] for i in batch],refs,scorer=L.normalized_similarity,score_cutoff=.8,dtype=np.float32,workers=3).max(1)
   for i,s in zip(batch,sims):
    _,src,d,pcm,t,*_=meta[i]
    if pcm in hashes:info['pcm']+=1;continue
    if t in scripts:info['script']+=1;continue
    if s>=.8:info['near80']+=1;continue
    if g=='dev' and any(w in t for w in names['lock']):info['heldword']+=1;continue
    rows.append(dict(id=i,ref=t,words=[w for w in names[g] if w in t],source='magic',speaker=h(sp[i])[:16],reason='sample',sec=d,pcm=pcm))
    hashes.add(pcm);scripts.add(t)
    if len(rows)==n:break
   if len(rows)==n:break
  assert len(rows)==n
  lines(tag+'.inputs.jsonl',[dict(id=z['id'],audio=audio[z['id']]) for z in rows])
  lines(tag+'.gold.jsonl',rows)
  save(tag+'.queries.jsonl',(D/f'{g}.queries.jsonl').read_text())
  for suffix in ('inputs','gold','queries'):
   name=f'{tag}.{suffix}.jsonl'
   if not (fdir/name).exists():os.link(D/name,fdir/name)
   assert sha(D/name)==sha(fdir/name)
  counts=Counter(w for z in rows for w in z['words'])
  out[tag]=dict(queries=len(names[g]),eligible=len(eligible),sample=n,speakers=len(set(z['speaker'] for z in rows)),sec=round(sum(z['sec'] for z in rows),3),negative=sum(not z['words'] for z in rows),positive=sum(bool(z['words']) for z in rows),events=sum(counts.values()),active=len(counts),excluded=info)
  print(tag,out[tag])
 dump('frequency.json',out)
 dump('frequency/hashes.json',{p.name:sha(p) for p in fdir.glob('*.jsonl')})
if __name__=='__main__':run()
