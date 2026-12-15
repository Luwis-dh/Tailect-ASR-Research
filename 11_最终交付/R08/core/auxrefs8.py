"""Optional projection of the very same single example used by the ordinary bank.
This command opens support files only. Saved records have no label or path.
"""
from audgrid8 import Project
from ear8 import Encoder,S,D,sha,engine,torch,version,readbank,R
from banks8 import source,group,full,B,write_or_check,readrows
import sys,json,time
def paths(label):
 if label=='factory':
  from cache8 import panel
  index={u['id']:u for u in panel('learn')}
  for r in json.load(open(S/'enrolled7.json')):
   k=index[r['id']]
   assert k['sha']==r['sha'] and k['ref']==r['word']
   yield r['word'],k['audio']
  return
 p=R/'spoken/gloss'/(label+'.refs.jsonl') if label in ('gloss','gloss.rival') else source(label)
 for row in readrows(p):
  yield row['id'],row['audio']
def auxfile(label):
 return B/('unit.'+group(label)+'.json')
def readaux(label,project,entries):
 a=json.load(open(auxfile(label)))
 assert a['digest']==project.digest and a['origin']==sha(B/(group(label)+'.json'))
 d=a['data']
 if label!='factory' and full(label).get('config',{}).get('factory',False):
  stock=json.load(open(auxfile('factory')))
  assert stock['digest']==project.digest and stock['origin']==sha(B/'factory.json')
  d={**stock['data'],**d}
 return torch.stack([project.unpack(dict(**e,**d[e['digest8']])) for e in entries])
@torch.inference_mode()
def encode(labels):
 torch.set_num_threads(2)
 from unit8 import Project as Alt
 from unitcache8 import trim
 from ear8 import encode8
 theta=Project();alt=Alt()
 enc=Encoder()
 for label in labels:
  cfg=full(label);t=time.monotonic()
  if label=='factory':pairs={e['word']:e for e in json.load(open(D/'factory8.json'))}
  else:
   if 'blind' in cfg:items=cfg['blind']
   else:items=cfg['config']['entries']
   pairs=dict(zip(cfg['record_ids'],items,strict=True))
  data={}
  for i,(key,f) in enumerate(paths(label)):
   e=pairs[key];x=engine.read_audio(f)
   v=theta.reference(enc.w,x)
   if i%30==0:
    a,b=theta.frames(enc,x)
    assert torch.equal(a,enc.frame(x)) and torch.equal(b,alt(encode8(enc.w,[x])[0]))
    assert torch.equal(v,trim(b,x))
   m=theta.pack(e,v)
   assert torch.equal(theta.unpack(dict(**e,**m)),v.cpu())
   data[e['digest8']]=m
  assert len(data)==len(pairs)
  obj=dict(digest=theta.digest,origin=sha(B/(label+'.json')),data=data)
  write_or_check(auxfile(label),json.dumps(obj,sort_keys=True,separators=(',',':')).encode())
  assert len(readaux(label,theta,list(pairs.values())))==len(pairs)
  print('[SAME EXAMPLE]',label,len(pairs),round(time.monotonic()-t,2),sha(auxfile(label)))
if __name__=='__main__':encode(sys.argv[1:])

