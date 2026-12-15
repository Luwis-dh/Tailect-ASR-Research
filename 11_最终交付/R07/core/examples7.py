"""Serial checks on historical demonstration cases only."""
from bench7 import *
def show():
 torch.set_num_threads(2);e=Engine();tok=e.w.processor.tokenizer
 names=[]
 for part in ['cold','coldold']:
  refs=rows(R/'panel'/(part+'.refs.jsonl'))
  config={'entries':[]}
  for t in refs:
   names.append(t['word'])
   v=e.teach(t['word'],t['audio']);config['entries'].append(v)
  (R/(part+'.bank.json')).write_text(json.dumps(config,ensure_ascii=False))
 print({w:tok.encode(w,add_special_tokens=False) for w in names})
 cases=rows(R/'panel'/'diag.inputs.jsonl')
 cases={z['id']:z['audio'] for z in cases if z['id'] in ['train-'+v for v in '72081 72657 82548 102972 93902 119380 75937 65068 78984'.split()]}
 for part,ids in [('dev',[75096,116736,97247,85413]),('lock',[110589,122773])]:
  for z in rows(O/'panel'/(part+'.inputs.jsonl')):
   if z['id'] in set('train-'+str(v) for v in ids):cases[z['id']]=z['audio']
 cases.update({'Grandfather':str(O/'demos/grandpa.wav')})
 allres=[]
 for mode in sys.argv[1:]:
  e.router.mode=mode
  e.configure({'factory':mode!='none'})
  for k,p in cases.items():
   v=e.transcribe(p);a=dict(mode=mode,id=k,hyp=v['text'],hits=v['hits'])
   allres.append(a)
   print(mode,k,v['text'][:42],[(t['word'],round(t['score'],3),t['used']) for t in v['hits']])
 (R/('sample'+sys.argv[1]+'.json')).write_text(json.dumps(allres,ensure_ascii=False,indent=1))
if __name__=='__main__':show()
