"""Replay the isolated recordings as a memorization control. Scale stress with permitted real words."""
from bench7 import *
def main():
 torch.set_num_threads(2);e=Engine()
 pool={z['id']:z for z in rows(O/'learn.jsonl') if z['kind']=='word' and z['id'] not in (93063,98279,82597)}
 a=[dict(id=z['id'],word=z['word'],audio=pool[z['id']]['audio']) for z in json.loads((R/'enrolled7.json').read_text())]
 c=[z for p in ['cold','coldold'] for z in rows(R/'panel'/(p+'.refs.jsonl'))]
 personal=[x for p in ['cold','coldold'] for x in json.loads((R/(p+'.bank.json')).read_text())['entries']]
 groups={}
 def decode(name,config,mode='c'):
  e.router.mode=mode
  e.configure(config);out=[]
  for j in range(0,len(a+c),16):
   g=(a+c)[j:j+16];x=[read_audio(z['audio']) for z in g]
   pred=e.recognize(x)
   for z,u in zip(g,pred):
    t=''.join(cc for cc in u['hyp'].replace('[不确定]','') if cc.isalnum())
    out.append(dict(word=z['word'],text=u['hyp'],ok=t==z['word']))
  print(name,len(e.router.words),[sum(v['ok'] for v in group) for group in [out[:64],out[64:74],out[74:]]])
  groups[name]=out
 decode('empty',dict(factory=False));decode('default',{})
 decode('taught',dict(entries=personal));decode('swap',dict(entries=personal),'swap')
 existing=set(x['word'] for x in a+c);more=[]
 for v in pool.values():
  if not v['ref'].isalnum() or not 2<=len(v['ref'])<=6 or v['ref'] in existing:continue
  try:more.append(e.teach(v['ref'],v['audio']))
  except ValueError:continue
  existing.add(v['ref'])
  if len(more)==114:break
 assert len(more)==114
 decode('large',dict(entries=personal+more))
 assert len(e.router.words)==192
 try:e.configure(dict(entries=personal+more+[personal[0]]))
 except ValueError:pass
 else:raise ValueError('expected bank size check')
 (R/'table7.json').write_text(json.dumps(groups,ensure_ascii=False,indent=1))
if __name__=='__main__':main()
