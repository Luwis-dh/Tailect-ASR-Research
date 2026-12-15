from listen import *
from collections import defaultdict
def tasks(group):
 if group=='natural':
  for line in open(D/'natural/inputs.jsonl'):
   d=json.loads(line);yield d['id'],read(d['audio'])
 elif group in ('dev','inventory','hold'):
  split='train' if group=='inventory' else 'validation'
  ids=set(map(int,open('runs/R02_audit/train.ids'))) if group=='inventory' else set(map(int,open('runs/R03_partition/dev1.ids')))
  for i,(p,t,s,d) in items(split).items():
   if group=='dev' and i in ids and i!=637 or group=='inventory' and i in ids and ('/vocabulary/' in p or '/word/' in p) and '/yubao_sentence/' in p or group=='hold' and i not in ids and 'yubao' in s:
    yield split+'-'+str(i),read(p)
 elif group=='stress':
  v=items('validation')
  rng=np.random.default_rng(77)
  for i in [2906,2988,3079,3434,3435,3437,3789,3888,2905,355]:
   x=read(v[i][0]);lo,hi=active(x,0x7ffff)
   y=x[int(lo*16000/13):int(hi*16000/13)]
   for name,w in [('trim',y),('noise',y+rng.normal(0,y.std()*.16,len(y))),('rate',np.interp(np.arange(0,len(y),1.08),np.arange(len(y)),y)),('embed',np.concatenate([read(v[17][0]),y,read(v[34][0])]))]:
    yield name+'-'+str(i),w.astype(np.float32)
  for n in (1,6,25):
   yield 'silence-'+str(n),np.zeros(n*16000,np.float32)
   yield 'noiseonly-'+str(n),rng.normal(0,.01,n*16000).astype(np.float32)
def main(group):
 dest=D/(group+'.results')
 dest.mkdir(exist_ok=True)
 todo=[]
 for i,x in tasks(group):
  if (dest/(i+'.json')).exists():continue
  for a,b,edge in engine.bounds(x,pauses=False):
   todo.append((i,a,b,edge,x[a:b],b==len(x)))
 if not todo:print('[DONE] cached');return
 start=time.time()
 reader=Reader()
 print('[START]',group,len(todo),round(time.time()-start,2))
 todo.sort(key=lambda r:len(r[4]))
 parts=defaultdict(list);cost=np.zeros(3)
 sizes={i:b for i,a,b,e,x,last in todo if last}
 j=0
 while j<len(todo):
  n=16 if len(todo[j][4])<160000 else 8
  g=todo[j:j+n]
  res,c=reader.infer([x[4] for x in g])
  cost+=c
  for z,(i,a,b,edge,x,last) in zip(res,g):
   if edge:z['hyp']+='[切分处待核]'
   parts[i].append(dict(**z,start=a/16000,end=b/16000))
   if sum(round((p['end']-p['start'])*16000) for p in parts[i])==sizes[i]:
    path=dest/(i+'.json')
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(id=i,**assemble(sorted(parts.pop(i),key=lambda p:p['start']))),ensure_ascii=False))
    os.replace(tmp,path)
  j+=len(g)
  if j%80==0 or j>=len(todo):print('[PROGRESS]',j,round(time.time()-start,2),cost.round(2),torch.cuda.max_memory_allocated()//2**20)
 assert not parts
 print('[DONE]',group)
if __name__=='__main__':main(sys.argv[1])
