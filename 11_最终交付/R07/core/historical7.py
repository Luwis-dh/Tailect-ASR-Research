"""Replay two legacy material blocks. Use the same order and padding as R06. No per-example hints in R07."""
from bench7 import *
import re
def norm(v):return ''.join(k for k in re.sub(r'\[.*?\]','',v) if k.isalnum())
def replay():
 torch.set_num_threads(2);e=Engine()
 data=rows(R/'panel/diag.inputs.jsonl')
 assert len(data)==377
 for mode in ['none','c','swap']:
  e.router.mode=mode;e.configure(dict(factory=mode!='none'))
  ans=[]
  for g in [data[:251],data[251:]]:
   for i in range(0,len(g),16):
    a=g[i:i+16];waves=[read_audio(z['audio']) for z in a]
    v=e.recognize(waves)
    ans.extend(dict(id=r['id'],text=norm(z['hyp'])) for r,z in zip(a,v,strict=True))
  print(mode,len(ans))
  (R/('original.'+mode+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in ans))
def info():
 out={}
 a=0
 for stem,w in [('Sister','姐姐'),('Hat','帽子')]:
  g=json.load(open(O/f'census_{stem}.wav.json'))
  assert len(g)==(251 if stem=='Sister' else 126)
  v={k:[x[k] for x in g] for k in ['V51','paired','wrong_audio','wrong_meaning']}
  for mode,name in [('none','empty'),('c','R07'),('swap','swap')]:
   z=rows(R/('original.'+mode+'.jsonl'))[a:a+len(g)]
   assert [x['id'] for x in z]==['train-'+str(x['id']) for x in g]
   v[name]=[x['text'] for x in z]
  a+=len(g)
  for sub in ['positive','new','foils','毛头','nonmagic']:
   selected=[i for i,x in enumerate(g) if (w in x['script'])==(sub not in ['foils','毛头']) and (sub!='new' or x['new']) and (sub!='毛头' or '毛头' in x['script']) and (sub!='nonmagic' or x['source']!='magic')]
   agg={k:sum(w in t[i] for i in selected) for k,t in v.items()}
   agg.update(n=len(selected),voices=len({g[i]['group'] for i in selected if g[i]['group']}))
   for gain,key in [(True,'gain'),(False,'loss')]:
    agg[key]=[g[i]['id'] for i in selected if (w in v['R07'][i])==gain and (w in v['empty'][i])!=gain]
   print(w,sub,agg)
   out[w+sub]=agg
 print('verified',a)
 (R/'historical.json').write_text(json.dumps(out,ensure_ascii=False,indent=1))
if __name__=='__main__':replay();info()
