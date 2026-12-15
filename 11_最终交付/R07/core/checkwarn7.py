from review7 import *
import numpy as np
def main():
 torch.set_num_threads(2)
 old=r3_stream.Engine(G/'model');new=Engine()
 v=list(map(json.loads,open(R/'panel/fresh.inputs.jsonl')))
 table={}
 for i in [1025,1772,803,1476]:
  x=read_audio(v[i]['audio']);a=checked(old,new,x)
  table[i]=a
  print(i,a['review_count'],[(z['word'],z['reason']) for z in a['hits'] if z['used']],a['new_calls'],a['new_decodes'])
 x=read_audio(v[1025]['audio'])
 sample=np.r_[x,np.zeros(16000*22,np.float32),x]
 for k,w in [('multi',sample),('silent',np.zeros(16000,np.float32))]:
  a=checked(old,new,w);table[k]=a
  print(k,a['review_count'],a['new_calls'],a['new_decodes'])
 new.configure({'factory':False})
 a=checked(old,new,x);assert not a['hits']
 (R/'checkwarnings.json').write_text(json.dumps(table,ensure_ascii=False,indent=1))
if __name__=='__main__':main()
