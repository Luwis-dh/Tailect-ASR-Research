"""Offline first-decision study using only historical V51 hypotheses."""
from locate7 import *
sys.path.insert(0,str(R/'auto'))
from parser7 import ctc_evidence
from lexicon7 import lexicon
def smooth(v,before,after):
 return F.max_pool1d(F.pad(v.transpose(1,2),(before,after),value=-1e4),before+after+1,1).transpose(1,2)
def setup():
 d=dual();m=q.Relate().cuda();m.load_state_dict(load(O/'relate900.pt')['net']);m.eval()
 loc=Locator().cuda();loc.load_state_dict(load(R/'loc1500.pt')['net']);loc.eval()
 v=load(O/'ctc7.pt');char={c:i for i,c in enumerate(v['chars'])}
 enc=[v['head'][k].cuda() for k in ('weight','bias')]
 words,s=lexicon({})
 tab=[torch.tensor(row,device='cuda') for row in zip(*[(char.get(w[0],0),char.get(w[1],0),float(w[0]==w[1]),len(w)==1,all(t in char for t in w[:2])) for w in words])]
 return d,m,loc,words,m(s[:,0]),d(s[:,1:]),enc,tab
def audio(d,m,h):
 x=F.avg_pool1d(h.transpose(1,2),7,1,3,count_include_pad=False).transpose(1,2)
 return m(x),d.scan(h)
@torch.no_grad()
def background(etc):
 d,m,_,words,keys,refs,_,_=etc
 g=learnset();h,off=hidden('learn');v=h.cuda().float().split(torch.diff(off).tolist())
 rng=random.Random(711);sample=rng.sample([i for i,z in enumerate(g) if z['kind']=='general'],320)
 a=q.pad_sequence([v[i] for i in sample],batch_first=True)
 mask=torch.arange(a.size(1),device='cuda')[None,:]<torch.tensor([len(v[i]) for i in sample],device='cuda')[:,None]
 y,z=audio(d,m,a)
 y,z=y[mask].half(),z[mask].half()
 s=2.8*(y.float()@keys.T)+3*(z.float()@refs.T)
 stat=s.quantile(.9993,dim=0)
 print('bg',s.shape,stat.min(),stat.max(),stat.mean())
 save(dict(y=y.cpu(),z=z.cpu()),R/'calib7.pt')
 return stat
@torch.no_grad()
def synth(part,etc,stat):
 d,m,loc,words,keys,refs,enc,tab=etc
 h,off=hidden(part);lens=torch.diff(off)
 tape=h.cuda().float().split(lens.tolist())
 states=load(C/(part+'.states'));tr=load(C/(part+'_trace.pt'))
 tlen=np.cumsum([0]+list(map(len,states['tokens'])));y=states['states'][:,:3]
 qv=loc.language(y.cuda().unbind(1))
 pg=np.load(C/(part+'_ptr2000.npz'))['val']
 gold=rows((O if part!='diag' else R)/'panel'/(part+'.gold.jsonl'))
 idx=[tr['ks'].index(k[0]) for k in tr['token']]
 ans=[]
 for j in range(0,len(tape),64):
  v=tape[j:j+64];h0=q.pad_sequence(v,batch_first=True);mask=torch.arange(h0.size(1),device='cuda')[None,:]<lens[j:j+64,None].cuda()
  x,x1=audio(d,m,h0);raw=x@keys.T;pair=x1@refs.T;mot=loc.acoustic(h0)
  ct,cp=ctc_evidence(h0,mask,tab,enc)
  single=(F.linear(h0,*enc).softmax(-1).index_select(2,tab[0]))*mask[...,None]
  cp=torch.maximum(cp,single*tab[2]*.10*torch.sigmoid(20*(smooth(raw,3,3)-.50)))
  ct2=cp.sum(1).clamp_min(1e-12).log()
  match=(2.8*raw+3*pair).masked_fill(~mask[...,None],-100)
  peak=match.amax(1)
  local=smooth(match,2,4)
  start=match.argmax(1)
  for r,x in enumerate(v):
   i=j+r;lo,hi=tlen[i:i+2];z=tr['obs'][i];t=gold[i]
   if not z or len(z['gap'])==0:continue
   prob=(qv[lo:hi-1]@mot[r,:len(x)].T*18).softmax(1)
   aligned=prob@local[r,:len(x)];best=prob.argmax(1)
   gap=-z['gap'].numpy()[:,idx]
   ids=np.array(z['tokens']);hit=np.isin(ids,np.array([k[0] for k in tr['token']]))
   a,b=np.where((gap<=4.5)&~hit[:,None])
   if not len(a):continue
   events=torch.stack([peak[r,b]-2.91,aligned[a,b]-2.91,peak[r,b]-stat[b],ct[r,b],ct2[r,b],best[a],start[r,b],prob.max(1).values[a]],-1).cpu().numpy()
   for k,(l,m0) in enumerate(zip(a,b)):
    w=words[m0];ref=t['ref'];old=norm(z['hyp'])
    ans.append(dict(id=t['id'],w=w,step=int(l),src=part,top=states['chars'][ids[l]],truth=w in ref,miss=w not in old,hit=w in old,gap=float(gap[l,m0]),p=float(pg[lo+l,m0]),**dict(zip(['audio','sync','z','ct','ct2','position','peak','mass'],map(float,events[k])))))
 (C/(part+'.timed')).write_text(''.join(json.dumps(z,ensure_ascii=False)+'\n' for z in ans))
 print('timed',part,len(ans))
if __name__=='__main__':
 torch.set_num_threads(2);etc=setup();stat=background(etc)
 for p in ['dev','lock','diag']:synth(p,etc,stat)
