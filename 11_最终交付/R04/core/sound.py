from match import *
from collections import defaultdict
def mel(x):
 x=torch.as_tensor(x).float()
 z=torch.stft(x,512,hop_length=320,win_length=480,window=torch.hann_window(480),return_complex=True,pad_mode='constant').abs().T
 w=torch.linspace(0,1,34)
 bins=(torch.exp(w*2.55)-1)*21
 m=torch.arange(257)[None]
 mat=torch.minimum((m-bins[:-2,None])/(bins[1:-1]-bins[:-2])[:,None],(bins[2:,None]-m)/(bins[2:]-bins[1:-1])[:,None]).clamp(0,1)
 h=(z@mat.T).clamp_min(1e-7)
 y=(h/h.amax(1,keepdim=True)).clamp_min(.025).log()
 y=y-y.mean(1,keepdim=True)
 return F.normalize(y,dim=1)*(h.amax(1,keepdim=True)/h.max()/.045).clamp(0,1)
def exemplar(x):
 lo,hi=active(x,100000)
 y=mel(x)
 return y[max(0,round(lo*50/13)+2):round(hi*50/13)-2]
def pack(src):
 b=defaultdict(list)
 for i,(w,y) in enumerate(src):
  if len(y)<7 or len(y)>110:continue
  for factor in (.8,.91,1,1.1,1.24):
   n=max(7,round(len(y)*factor))
   z=F.interpolate(y.T[None],size=n,mode='linear',align_corners=True)[0].T
   b[n].append((i,F.normalize(z.flatten(),dim=0)))
 return [w for w,y in src],[(k,torch.tensor([i for i,z in v]),torch.stack([z for i,z in v]).T.contiguous()) for k,v in b.items()]
def scan(x,db):
 names,bank=db
 y=mel(x)
 top=torch.zeros(len(names))
 loc=torch.zeros(len(names),2,dtype=torch.int)
 for n,ix,z in bank:
  if n>len(y):continue
  u=y.unfold(0,n,1).transpose(1,2).flatten(1)
  scores,j=(F.normalize(u)@z).max(0)
  mask=scores>top[ix]
  top[ix[mask]]=scores[mask]
  loc[ix[mask]]=torch.stack((j[mask],j[mask]+n),1).int()
 return [(names[i],round(float(top[i]),4),*loc[i].tolist()) for i in top.topk(3).indices.tolist()]
def run():
 from bench import tasks
 a=items('train');v=items('validation')
 ids=sorted(map(int,open('runs/R02_audit/train.ids')))
 src=[(a[i][1],exemplar(read(a[i][0]))) for i in ids if 'yubao_sentence/vocabulary' in a[i][0]]
 db=pack(src)
 pairs=json.load(open(D/'lex/pairs.json'))
 out=[(t,scan(read(a[j][0]),db)) for i,j,t in pairs]
 print('pairs',sum(t==s[0][0] for t,s in out))
 json.dump(out,open(D/'soundpairs.json','w'),ensure_ascii=False)
 for i in map(int,open('runs/R03_partition/dev1.ids')):
  if '/vocabulary/' in v[i][0] and len(v[i][1])>=2:src.append((v[i][1],exemplar(read(v[i][0]))))
 db=pack(src)
 torch.save(src,D/'sounds.pt')
 out={}
 for g in ['stress','dev']:
  for i,x in tasks(g):out[i]=scan(x,db)
  json.dump(out,open(D/'soundscan.json','w'),ensure_ascii=False)
  for p in (.65,.7,.75,.8,.85,.9):
   hits=[(i,q[0][0],v[int(i.split('-')[1])][1]) for i,q in out.items() if q[0][1]>=p and i.startswith('validation')==(g=='dev')]
   print(g,p,len(hits),sum(w in t for i,w,t in hits))
if __name__=='__main__':
 torch.set_num_threads(1);run()
