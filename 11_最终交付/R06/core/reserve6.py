"""Pre-specified independent follow-up on newly quarantined R06 rows.
R06, as elsewhere, is reloaded directly from the release artifact.
"""
from final6 import *
from teach6 import *
from bench import evaluate
import gc
def loadstudent(e):
 cp=torch.load(D/'tutor64.pt',map_location='cuda',weights_only=True)
 assert cp['mode']=='900' and cp['words']==sorted(json.load(open(D/'solo.json')))
 model=Relate();model.load_state_dict(torch.load(D/'relate900.pt',map_location='cpu',weights_only=True)['net'])
 model.eval().requires_grad_(False).cuda()
 h=Tutor();h.load_state_dict(torch.load(D/'tutor360.pt',map_location='cpu',weights_only=True)['net']);h.eval().requires_grad_(False).cuda()
 return Live(e,h,bare(),model,cp['bank'],cp['values']).install()
def student(part):
 e=old()
 evaluate(e,'V51',part)
 d=loadstudent(e)
 evaluate(e,'tutor',part,d)
 d.values=d.values.roll(1,0)
 evaluate(e,'tutorrot',part,d)
 d.remove()
def packaged(part):
 e=runtime6.Engine()
 evaluate(e,'R06',part,e.branch)
@torch.inference_mode()
def acoustic(e,part,gloss):
 t=bare();metric=Relate();metric.load_state_dict(torch.load(D/'relate900.pt',map_location='cpu',weights_only=True)['net'])
 metric=metric.cuda().eval()
 keys=torch.load(D/'tutor64.pt',map_location='cuda',weights_only=True)['bank'][0]
 g,h=represent(e,t,part)
 a,mask=pad(h)
 allv=(metric(a)@keys.T).masked_fill(~mask[:,:,None],-2)
 score,idx=allv.max(1)
 a=score.cpu().numpy()
 print('[MATCH]',part,report(gloss,g,a))
 np.savez(D/(part+'.student.npz'),score=a,idx=idx.cpu().numpy())
if __name__=='__main__':
 torch.set_num_threads(2)
 for name in sys.argv[1:]:
  if name=='acoustic':acoustic(old(),'reserve',sorted(json.load(open(D/'solo.json'))))
  else:
   student(name);gc.collect();torch.cuda.empty_cache()
   if name=='reserve':packaged(name)
  gc.collect();torch.cuda.empty_cache()
 print('[DONE]')
