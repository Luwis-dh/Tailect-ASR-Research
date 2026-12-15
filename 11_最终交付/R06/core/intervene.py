"""Separate latent memory retrieval, synthetic robustness and genuine recording transfer."""
from final6 import *
from bench import *
from scipy.signal import resample_poly
def items():
 m=rows(P/'memory.inputs.jsonl')
 truth={z['id']:z['ref'] for z in rows(P/'memory.gold.jsonl')}
 train=rows(D/'learn.jsonl')
 keys={z['ref'] for z in train if z['kind']=='word' and z['id'] not in (82597,98279,93063)}
 valid=rows(D.parents[1]/'tiantai_ready_1214/validation.jsonl')
 r=[dict(id='validation-'+str(i),audio=valid[i-1]['audio'],ref=t) for i,s,d,h,t,*_ in json.load(open(D.parent/'runs/R02_audit/validation_private.json')) if '/word/' in valid[i-1]['audio'] and t in keys and not any(z['sha']==h for z in train)]
 sets=dict(raw=[],warp=[],other_recording=[])
 for j,v in enumerate(m):
  y=engine.read_audio(v['audio']);rng=np.random.default_rng(6030+j)
  z=resample_poly(y,92 if j%2 else 108,100)
  u=np.pad(z*.65+rng.standard_normal(len(z))*max(.0001,np.std(z)*.025),(2533,181)).astype(np.float32)
  for k,x in [('raw',y),('warp',u)]:sets[k].append((v['id'],truth[v['id']],x))
 for v in r:sets['other_recording'].append((v['id'],v['ref'],engine.read_audio(v['audio'])))
 return sets
def run():
 torch.set_num_threads(2)
 sets=items();out={}
 e=runtime6.Engine();b=e.branch
 originals=b.net.value.detach().clone()
 @torch.no_grad()
 def collect(key):
  out[key]={}
  for tag,items0 in sets.items():
   a=[]
   for i in range(0,len(items0),16):
    take=items0[i:i+16];results=e.recognize([v[2] for v in take])
    for (k,r,_),z in zip(take,results,strict=True):a.append(dict(id=k,ref=r,hyp=norm(z['hyp'])))
   out[key][tag]=a;print(key,tag,len(a),sum(x['ref']==x['hyp'] for x in a))
 collect('R06')
 with torch.no_grad():b.net.value.copy_(originals.roll(1,0))
 collect('shifted_word_values')
 b.remove();collect('mid50')
 del e,b
 e=old();collect('V51')
 with open(D/'intervention.json','x') as f:json.dump(out,f,ensure_ascii=False)
if __name__=='__main__':run()
