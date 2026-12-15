"""CPU pre-flight. Only aggregate diagnostics may be emitted."""
from cohort8 import *
import gc,resource

def main():
 assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
 torch.set_num_threads(2)
 torch.set_num_interop_threads(1)
 proofs=sealed()
 original=load(G/'gridB.pt')
 model=Grid()
 model.load_state_dict(original['net'])
 n=sum(p.numel() for p in model.parameters())
 print('[N]',n)
 assert n==622514
 for j in CHECKS:
  e=load(G/f'gridB-{j}.pt')
  assert e['spec']==ORIGIN and e['j']==j
  if j==STEPS:
   assert all(torch.equal(e['net'][k],v) for k,v in original['net'].items())
 result={}
 for arm in ['tiny','middle','fixed']:
  print('[BEGIN]',arm)
  torch.manual_seed(SEED)
  data=Intervention(arm,'cpu')
  for j in range(41):
   seed=SEED*1131357+j
   ix,mask,words=data.choose(seed,BATCH)
   if arm=='fixed':
    ref,skip,control=Mixed.choose(data,seed,BATCH)
    assert np.array_equal(ref,data.control[j]) and control==words
    assert np.array_equal(mask,suppress([data.text[i] for i in data.query_of[ix]],words))
   if j==26:
    z=dict(j=j+1,**data.backup(j+1))
    data.history.fill(-1);data.fixed.clear()
    if arm=='fixed':data.control.fill(-1)
    data.restore(z)
  result[arm]=data.data
  if arm=='tiny':
   model.zero_grad()
   torch.manual_seed(SEED*1131357)
   d=data.batch(SEED*1131357,BATCH,True)
   loss,info=episode(model,d)
   assert torch.isfinite(loss)
   loss.backward()
   assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
   del d,loss,info
  del data
  gc.collect()
  print('[CHECKED]',arm,'RSS MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024)
 print('[CPU PASS]',output('preflight8.json',dict(train=proofs,check=digest(Path(__file__)),inputs=result,params=n,checked_batches_per_arm=41)))
if __name__=='__main__':main()
