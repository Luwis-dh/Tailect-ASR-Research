"""Reweight at fitting time only. No spelling, length, class or support type needed in deployment.
Compare entire held banks with word / recording / transcript reuse removed in this last stage.
"""
from overlapfit8 import *
def one(split,name,n):
 tic=time.monotonic();seed=811292
 a,y,w,bank,meta,files=readset(BASE/'training'/('calib8_'+split),n)
 fields,held=ids(split,n,meta)
 pos,whole,length,q,r,c=fields.T
 assert (length>0).all()
 valid=bank%7==1;train=(~valid)&(q==1)&(r==1)&(c==1)
 weight=np.where(length==1,.12,np.where((whole==1)&(length<=3),3.,1.))
 x=a.astype('float32')
 actual=weight*w;actual*=w.sum()/actual.sum()
 assert y[train].sum()>=4000 and np.isfinite(actual).all()
 model,t=fit(x[train],y[train],actual[train],seed,108)
 pred=np.zeros(len(x));pred[valid]=model.decision_function(x[valid])
 tests={'all':valid,'short_form':(whole==1)&valid,'multi_short_form':(whole==1)&valid&(length>=2),
        'single':(whole==1)&valid&(length==1),'crop':(whole==0)&valid,
        'crop2':(whole==0)&valid&(length==2),'crop3plus':(whole==0)&valid&(length>2)}
 checks={}
 for k,s in tests.items():
  info=metrics(pred[s],y[s]);checks[k]=info
  print('[CONTROL]',k,info['events'],info['ap'],info['p75'])
 _,out=fit(x,y,actual,seed,108)
 path=BASE/'models'/(name+'.json')
 spec=dict(fit=meta,order=files,columns=list(range(x.shape[1])),iters=108,seed=seed,script=checksum(Path(__file__)),mode='weighted')
 with open(path,'x') as f:json.dump(dict(spec=spec,tree=out),f,separators=(',',':'),allow_nan=False)
 with open(BASE/'logs'/(name+'.json'),'x') as f:json.dump(dict(control=checks,model=checksum(path)),f,indent=1)
 print('[OUT]',checksum(path),round(time.monotonic()-tic,2))
if __name__=='__main__':one(sys.argv[1],sys.argv[2],int(sys.argv[3]))

