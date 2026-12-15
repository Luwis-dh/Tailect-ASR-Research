from safe import *
import hashlib
sys.path.insert(0,str(D/'natural'))
import score
def retro():
 t=Safe.__new__(Safe)
 t.db=pack(torch.load(D/'sounds.pt',weights_only=True))
 t.bank=torch.load(D/'reference.pt',weights_only=True)
 stats=Counter()
 cases=[]
 for g in score.load(D/'natural/gold.jsonl'):
  i=g['id']
  z=json.load(open(D/'natural.results'/(i+'.json')))
  x=read(g['audio'])
  pieces=[]
  for s in z['segments']:
   if s['status']=='silent':pieces.append(s);continue
   a,b=s['start'],s['end']
   w=x[round(a*16000):round(b*16000)]
   q=t.combine(s['old_hyp'],s['f1_hyp'],s['ctc'],s['seq'],s['hits'],s['top'],b-a,s['complete'],w)
   pieces.append(q)
   stats['notes']+=len(q['notes'])
   for n in q['notes']:
    if n['target'] in norm(g['ref']):stats['in_ref']+=1
    if n['target'] not in norm(q['old_hyp']):
     stats['additional']+=1;stats['additional_ref']+=int(n['target'] in norm(g['ref']))
  a,b=[norm(''.join(p[k] for p in pieces)) for k in ('old_hyp','hyp')]
  ref=norm(g['ref'])
  dt=L.distance(a,ref)-L.distance(b,ref)
  ra,rb=[score.testrow(g,k) for k in [a,b]]
  stats.update(n=1,changes=a!=b,gain=dt>0,loss=dt<0,difference=dt,a_hits=sum(ra['hits'].values()),b_hits=sum(rb['hits'].values()))
  if a!=b:cases.append((i,dt))
 out=dict(stats=stats,cases=cases)
 (D/'retro.json').write_text(json.dumps(out,ensure_ascii=False))
 print('[RETRO]',out)
def measure():
 start=time.time()
 r=Safe()
 timing={'cold':time.time()-start}
 v=items('validation')
 probes=[read(v[i][0]) for i in (3789,655,2189,4415,2906,2988,3437,355,3888,4958,5631,4916)]+[read(D/'long_train-149.wav')]
 run(r,probes[0])
 data=[]
 for i,x in enumerate(probes):
  z=run(r,x)
  data.append([round(len(x)/16000,3),*z['cost'],z['complete']])
  print('[TIMING]',i,data[-1])
 for k in [1,6,25]:
  for x in [np.zeros(k*16000,np.float32),np.random.default_rng(k).normal(0,.025,16000*k).astype('float32')]:
   z=run(r,x)
   assert not norm(z['text']) and not any(s['notes'] for s in z['segments'])
 timing.update(data=data,silent_pass=6,peak=torch.cuda.max_memory_allocated()//2**20)
 (D/'timing.json').write_text(json.dumps(timing))
 print('[DONE]',timing['peak'])
if __name__=='__main__':
 torch.set_num_threads(1)
 if 'retro' in sys.argv:retro()
 else:measure()
