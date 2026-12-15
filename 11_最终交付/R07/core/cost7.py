"""Secondary veto study only. Use the previously frozen vocabulary and criteria."""
from pathlib import Path
import json,hashlib,subprocess,sys
R=Path('R07')
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return list(map(json.loads,open(f)))
def check(p):
 script='coldscore7' if p=='cold' else 'score7'
 files={name:R/(p+'.'+name+'.jsonl') for name in ['V51','veto']}
 path=R/(p+'.veto.json')
 if not path.exists():subprocess.run([sys.executable,'-B',str(R/'panel'/(script+'.py')),p]+[n+'='+str(s) for n,s in files.items()]+['--out',str(path)],check=True)
 new=json.load(open(path))['models']['veto']
 old=json.load(open(R/(p+'.final.json')))['models']['R07']
 a=read(files['veto']);b=read(R/(p+'.R07.jsonl'))
 assert new['file']==digest(files['veto']) and old['file']==digest(R/(p+'.R07.jsonl'))
 assert [i['id'] for i in a]==[i['id'] for i in b]
 out=dict(file=new['file'],n=len(a),active=sum(any(h['used'] for h in i['hits']) for i in a),different=sum(x['text']!=y['text'] for x,y in zip(a,b)),statuses=sum(i['status']!='ok' for i in a))
 if p=='cold':out.update(stats=new['tables']['all'])
 else:
  out.update(stats=new['scan64']['all'])
  for k in ['extended','extra']:
   def add(m):return {(s,w) for s,v,_ in m['scan64']['changes'][k] for w in v}
   one,two=add(old),add(new);out[k]=dict(retained=len(one&two),removed=len(one-two),new=len(two-one))
  out['digits']=new['groups']['all']['digits'];out['neg']=new['groups']['all']['neg']
 print(p,out)
 return out
if __name__=='__main__':
 results={p:check(p) for p in sys.argv[1:]}
 if set(results)=={'fresh','foil','cold'}:(R/'cost.json').write_text(json.dumps(results,indent=1,ensure_ascii=False))
