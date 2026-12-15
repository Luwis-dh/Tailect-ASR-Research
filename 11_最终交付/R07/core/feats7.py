from common7 import *
@torch.no_grad()
def export():
 torch.set_num_threads(2);t=q.bare()
 for part in sys.argv[1:]:
  g,x=feature(part);v=[]
  for j in range(0,len(x),100):
   with torch.autocast('cuda',dtype=torch.bfloat16):z=t.hidden(torch.cat(x[j:j+100]).cuda())
   v.append(z.half().cpu())
  np.savez(C/(part+'_ctc.npz'),h=torch.cat(v).numpy(),offsets=np.cumsum([0]+list(map(len,x))),ids=np.array([str(z['id']) for z in g]))
  print('ready',part,len(g))
if __name__=='__main__':export()
