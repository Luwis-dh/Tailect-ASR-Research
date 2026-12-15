"""Does an acoustic veto retain the ability to write arbitrary temporary labels?
Only opened sets. Match formal Speller cue extraction. Diagnostic batched ASR.
"""
import os,sys,json
from focusdev8 import torch,R,Index,Encoder,spanmask,source,material,permutation,readbank,assignment,test,openlearner,prefix,np
from trial8 import wordlist,MASK,normalize
from lesson8 import cues
from aliasjudge8 import evaluate
@torch.inference_mode()
def signals(label,ix,wrong):
 words,refs,xs,gold,_=material('hearB',label)
 w,_,key=readbank(assignment(label),ix.encoder.fmt)
 assert sorted(words)==w
 order=permutation(w,'salt') if wrong else list(range(len(w)))
 ix.install(key[order],None)
 assert ix.text is None and ix.table is None
 x=np.load(R/'training/devThin'/label/'soundThin.npz')
 assert x['qid'].tolist()==[str(z['id']) for z in gold]
 rid=x['rid'].tolist();score=x['score'][:,[rid.index(w[j]) for j in order]]
 assert len(rid)==len(w)
 ids=sorted(range(len(xs)),key=lambda i:len(xs[i]))
 result=[None]*len(xs)
 for j in range(0,len(ids),18):
  g=ids[j:j+18]
  h=torch.nn.utils.rnn.pad_sequence([xs[i] for i in g],batch_first=True).cuda().float()
  m=spanmask(torch.tensor([len(xs[i]) for i in g],device=h.device),h.size(1))
  d=ix.batch(h,m);d['b']=torch.full_like(d['a'],.24)
  c,t,features=cues(d,m,mode='audio')
  for i,a,b,e in zip(g,c.tolist(),t.tolist(),features.tolist()):
   result[i]=[(k,y,u,float(score[i,k])) for k,y,u in zip(a,b,e)]
 assert all(len(row)==6 for row in result)
 return result
def compare(name):
 out={}
 for label in ('cold','proxy'):
  w=sorted(wordlist(label));sub=set(w)-set(MASK)
  _,gs=source(label);pred={}
  for f in sorted((R/'training/focusdev').glob(name+'.'+label+'.alias*.jsonl')):
   data=[json.loads(z) for z in f.read_text().splitlines()]
   assert [z['id'] for z in data]==[z['id'] for z in gs]
   pred[f.name[len(name+'.'+label+'.'):-6]]=[normalize(z['text']) for z in data]
  if not pred:continue
  report=evaluate([z['ref'] for z in gs],w,sub,pred,np.zeros(len(gs)),np.zeros((len(gs),len(w)),bool),'aliaswrong.-0.5')
  # Independent recording clusters are not available here. Suppress dummy contrasts.
  for k,r in report['models'].items():
   r.pop('paired_to_wrong')
   print('[ASSIGN]',name,label,k,*[r['all'][c] for c in ('events','detected','fp','fp_utterances')],*[r['new'][c] for c in ('events','detected','fp')])
  out[label]=report
 f=R/'logs'/('assign.'+name+'.json')
 assert len(out)==2
 txt=json.dumps(out,sort_keys=True,indent=1,allow_nan=False)
 if f.exists():assert f.read_text()==txt
 else:f.write_text(txt)
def run(name):
 os.umask(0o077);torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.43)
 l,spec=openlearner(name);prefix(l.e)
 ix=Index(Encoder(False),['gridA','gridB'])
 for label in ('cold','proxy'):
  seq=signals(label,ix,False)
  for value in (-.5,-2.,.75):test(l,spec,name,label,'alias',value,seq)
  seq=signals(label,ix,True);test(l,spec,name,label,'aliaswrong',-.5,seq)
 compare(name)
if __name__=='__main__':
 if len(sys.argv)>2:compare(sys.argv[1])
 else:run(sys.argv[1])

