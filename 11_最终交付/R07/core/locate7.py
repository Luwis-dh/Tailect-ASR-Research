from pointer7 import *
class Locator(nn.Module):
 def __init__(self):
  super().__init__()
  self.q=nn.ModuleList([nn.Sequential(nn.LayerNorm(2048),nn.Linear(2048,160,bias=False)) for _ in LAY])
  self.query=nn.Sequential(nn.LayerNorm(480),nn.SiLU(),nn.Dropout(.1),nn.Linear(480,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,128))
  self.key=nn.Sequential(nn.Linear(384,256),nn.LayerNorm(256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,128))
  self.left=nn.Linear(384,128,bias=False);self.right=nn.Linear(384,128,bias=False)
 def acoustic(self,h):
  a=self.key(h)
  a=a+F.pad(self.left(h[:,:-1]),(0,0,1,0))+F.pad(self.right(h[:,1:]),(0,0,0,1))
  return F.normalize(a,dim=-1)
 def language(self,hs):
  x=torch.cat([m(v.float()) for m,v in zip(self.q,hs)],-1)
  return F.normalize(self.query(x),dim=-1)
def examples2(g,st,al):
 chars=st['chars'];p=0;samples=[]
 for i,(v,z) in enumerate(zip(st['tokens'],g)):
  s=z['ref'];u=''.join(norm(chars[k]) for k in v[:-1])
  if u!=s or al['pos'][i] is None or z['kind']=='word' or len(s)<3:
   p+=len(v);continue
  j=0;f=al['pos'][i]
  for k in v[:-1]:
   w=norm(chars[k])
   if w:samples.append((i,p,f[j],f[j+len(w)-1]))
   p+=1;j+=len(w)
  p+=1
 return samples
def train():
 torch.set_num_threads(2);torch.set_float32_matmul_precision('high');torch.manual_seed(724)
 g=learnset();h,off=hidden('learn');h=h.cuda();off=off.cuda()
 st=load(C/'learn.states');samples=examples2(g,st,load(C/'align.pt'))
 print('positions',len(samples))
 d=torch.tensor(samples,device='cuda');st=st['states'][:,:3].contiguous().cuda()
 model=Locator().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.001,fused=True)
 start=0;N=1500;tic=time.time()
 if (R/'loc.resume').exists():
  ck=load(R/'loc.resume');start=ck['step'];model.load_state_dict(ck['net']);opt.load_state_dict(ck['opt'])
 for j in range(start,N):
  torch.manual_seed(788654+j);idx=torch.randint(len(d),(192,),device='cuda')
  utter,step,pos,end=d[idx].T
  time_id=torch.arange(65,device='cuda')[None,:]
  t=pos[:,None]+time_id-torch.randint(10,55,(len(idx),1),device='cuda')
  frame=off[utter,None]+t
  mask=(frame>=off[utter,None])&(frame<off[utter+1,None])
  tape=h[frame.clamp(0,len(h)-1)].float()*mask[...,None]
  target=(-(t-pos[:,None]).float().square()*.95).masked_fill(~mask,-1000.).softmax(-1)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   a=model.acoustic(tape);q0=model.language(st[step].unbind(1))
   s=(q0[:,None,:]@a.transpose(1,2)).squeeze(1).float()*25
  loss=F.cross_entropy(s.masked_fill(~mask,-1000.),target)
  opt.zero_grad(set_to_none=True);loss.backward()
  opt.param_groups[0]['lr']=.0008*min(1,(j+1)/30)*(.1+.9*.5*(1+math.cos(math.pi*j/N)))
  nn.utils.clip_grad_norm_(model.parameters(),1.5);opt.step()
  if j in [0,99,499,999,N-1]:
   print('loc',j+1,round(float(loss.detach()),4),round(float(((s.argmax(1)-target.argmax(1)).abs()<=2).float().mean()),4),round(time.time()-tic,2))
   save(dict(step=j+1,net=model.state_dict(),opt=opt.state_dict()),R/'loc.resume')
   save(dict(net=model.state_dict()),R/f'loc{j+1}.pt')
if __name__=='__main__':train()
