from data6 import *
from fusion import *
from torch.nn.utils.rnn import pad_sequence
def pretrain():
 torch.set_num_threads(2);torch.manual_seed(601)
 g,x=data()
 chars='~'+''.join(sorted(set(''.join(r['ref'] for r in g))))
 idx={t:i for i,t in enumerate(chars)}
 targets=[torch.tensor([idx[t] for t in v['ref']]) for v in g]
 model=Bridge().cuda();clf=nn.Linear(384,len(idx)).cuda()
 par=list(model.parameters())+list(clf.parameters())
 opt=torch.optim.AdamW(par,lr=.001,fused=True)
 start=time.time();epoch=0
 if (D/'ctc.resume').exists():
  d=torch.load(D/'ctc.resume',weights_only=True,map_location='cpu')
  model.load_state_dict(d['net']);clf.load_state_dict(d['head']);opt.load_state_dict(d['opt']);epoch=d['epoch']
 for e in range(epoch,7):
  torch.manual_seed(601+e)
  rng=random.Random(601+e)
  order=sorted(range(len(x)),key=lambda j:len(x[j])*rng.uniform(.85,1.15))
  groups=[]
  while order:
   n=min(144,4300//len(x[order[-1]]))
   groups.append(order[-n:]);del order[-n:]
  rng.shuffle(groups);total=0.
  for k,ix in enumerate(groups):
   v=pad_sequence([x[j] for j in ix],batch_first=True).cuda()
   lens=torch.tensor([len(x[j]) for j in ix])
   lab=torch.cat([targets[j] for j in ix]).cuda()
   sizes=torch.tensor([len(targets[j]) for j in ix])
   with torch.autocast('cuda',dtype=torch.bfloat16):
    logits=clf(model.hidden(v))
   loss=F.ctc_loss(logits.float().log_softmax(-1).transpose(0,1),lab,lens,sizes,zero_infinity=True)
   opt.param_groups[0]['lr']=[.002,.0016,.0012,.0009,.0006,.00035,.00018][e]*min(1.,(e*100+k+1)/35)
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(par,3);opt.step()
   total+=loss.detach()
  state=dict(net=model.state_dict(),head=clf.state_dict(),epoch=e+1,chars=chars)
  save(state,D/f'ctc{e+1}.pt');save(dict(**state,opt=opt.state_dict()),D/'ctc.resume')
  print('[CTC]',len(idx),e+1,float(total)/len(groups),round(time.time()-start,2),torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':pretrain()
