"""Post-unseal paired scoring only. All ID and input digests are verified before running."""
import json,sys,subprocess,hashlib,argparse,os
from pathlib import Path
os.umask(0o077)
P=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(l) for l in open(p)]
def report(names,out):
 def run(program,args,dest):
  child=[sys.executable,str(P/(program+'.py')),*args,'--out',str(dest)]
  subprocess.run(child,check=True)
  return json.loads((dest/'summary.json' if dest.is_dir() else dest).read_text())
 assert len(names)==len(set(names))>=2 and names[0]=='V51'
 plan={}
 for part in ('lock','transfer','general'):
  k=part+'.gold.jsonl'
  meta=json.loads((P/('summary.json' if part=='lock' else part+'.json')).read_text())
  assert meta['files'][k]==sha(P/k)
  ids=set(z['id'] for z in rows(P/k))
  plan[part]={}
  for name in names:
   f=P.parent/f'{part}.{name}.jsonl'
   a=rows(f)
   assert len(a)==len(ids) and {z['id'] for z in a}==ids
   plan[part][name]=sha(f)
 labels={'ear.jsonl':'292036c99adb64a49ed73e2f17be4306764bf10eab411d0599a5da8427def4eb','triplets.jsonl':'51c0102564eb6eb9dc91c0517aded3a5e7d47f25cc8d88925725b8f167640a28','accepted.json':'df03454f713ed36b7a5bd6f5e2977e896ea189df5ce3e78383e7dc24d4a08c8a','score.py':'a071cb67146384c7124804ee35b2c987c04ae6384d965d0ca33a36eca2c5f368'}
 for k,digest in labels.items():assert sha(P/k)==digest,k
 out.mkdir(parents=True,exist_ok=False)
 result=dict(inputs=plan,labels=labels)
 for part in plan:
  specs=[str(name)+'='+str(P.parent/f'{part}.{name}.jsonl') for name in names]
  if part!='general':
   result['ear_'+part]=run('ear_score',[part,*specs],out/('ear_'+part))
  result['alias_'+part]=run('alias',[part,*specs],out/('alias_'+part+'.json'))
  if part=='lock':result['solo_hear']=run('hear_solo',specs,out/'solo_hear.json')
  if part=='general':result['conserve']=run('conserve',specs,out/'conserve.json')
 f=out/'secondary.json'
 with f.open('x') as w:json.dump(result,w,ensure_ascii=False,indent=1)
 print('[DONE]',sha(f))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('names',nargs='+');p.add_argument('--out',type=Path,required=True)
 a=p.parse_intermixed_args()
 report(a.names,a.out)
