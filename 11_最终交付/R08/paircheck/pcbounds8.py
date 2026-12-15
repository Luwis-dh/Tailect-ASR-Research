"""Quantify rounding, energy and mask effects on all source waveforms."""
from pcscore8 import *
from pcstats8 import met
def timecount(n):return n//100*13+(n%100+7)//8
def lens(length):
 batch=np.concatenate([np.repeat(v.max(),len(v)) for v in np.array_split(length,range(48,len(length),48))])
 full=np.minimum((length+159)//160,batch//160)
 return length//160,full
def main():
 q=ready();cursor=0;kinds=[];accept=[]
 f=D/'private_isolated.npz';a=np.load(f,allow_pickle=False)
 assert digest(f)==json.loads((D/'gpu8.json').read_text())['feature']
 tape=a['tape'];h=a['h']
 for r in q:
  lng=len(r['words'])*2
  accepted=tape[cursor:cursor+lng,3]
  kinds+=[r['kind']]*lng;cursor+=lng
  if r['kind']=='lex':
   kinds+=['mix']*4;cursor+=4
  else:accept.append(accepted.all())
 assert len(kinds)==cursor==5882
 good=np.array(accept,bool);assert good.shape==(543,) and good.sum()==542
 sample,first,last,valid=tape.T
 one,batch=lens(sample)
 z=timecount(batch)
 begin=np.minimum(z-1,np.floor(first*13/16000).astype(int))
 end=np.minimum(z,np.maximum(begin+1,np.rint(last*13/16000).astype(int)))
 frame=(begin>0)|(end<z)
 energy=(first>0)|(last<sample)
 observed=(h[:,0]!=h[:,1]).any(axis=(1,2))
 assert not (observed&~frame).any()
 cells={'mel_longer':batch>one,'tower_longer':timecount(batch)>timecount(one),'energy_trim':energy,
  'frame_trim':frame,'changed':observed,'frame_only':~energy&frame,'energy_only':energy&~frame,
  'cut_both':energy&frame,'changed_no_energy':observed&~energy,'same_despite_frame':frame&~observed}
 counts={}
 for name in ['all','lex','triplet','mix']:
  v=np.ones(len(kinds),bool) if name=='all' else np.array(kinds)==name
  counts[name]=dict(n=int(v.sum()),**{k:int(m[v].sum()) for k,m in cells.items()})
  print('[FRAME]',name,counts[name])
 valid_only={}
 for mode in ['inside','cut','trim']:
  values=np.load(D/f'private_{mode}.npz',allow_pickle=False)
  tri=np.array([q[j]['kind']=='triplet' for j in values['row']])
  stats={}
  for term,k in [('near',1),('far',2)]:
   x=values['whole'][tri&(values['comp']==k),:,0][good]
   stats[term]={key:float(v.mean()) for key,v in met(x).items() if key in ('hit','both','anchor')}
  valid_only[mode]=stats
  print('[VALID]',mode,stats)
 commit('bounds8.json',dict(accepted=int(good.sum()),counts=counts,trios=valid_only,
   program=digest(Path(__file__)),feature=digest(f),checks=digest(D/'singlefix8.md')))
if __name__=='__main__':main()
