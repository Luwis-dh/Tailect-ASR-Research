"""Summaries only. Keep plaintext speaker material, all private hypotheses, recordings and weights on the authorized instance."""
from pathlib import Path
import json,hashlib,subprocess,zipfile,os
R=Path('R07')
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return list(map(json.loads,open(p)))
def ck():
 for file in [R/'selection.lock',R/'panel/lock7.sha256',R/'panel/cold7.sha256',R/'stress.sha256',R/'panel/stress.sha256']:
  subprocess.run(['sha256sum','--quiet','-c',str(file)],check=True)
 subprocess.run(['sha256sum','--quiet','-c','../release7.sha256'],cwd=R/'auto',check=True)
def bundle():
 ck()
 score={};pred={}
 for part in ['fresh','foil','cold','coldold','dev','lock','general','reserve','transfer']:
  path=R/(part+'.final.json');score[part]=sha(path)
  folder=R if part in ('fresh','foil','cold','coldold') else R.parent/'R06'
  ids=[v['id'] for v in read(folder/'panel'/(part+'.inputs.jsonl'))]
  assert len(ids)==len(set(ids))
  for name,z in json.load(open(path))['models'].items():
   f=R/(part+'.'+name+'.jsonl')
   if not f.exists():f=folder/f.name
   assert sha(f)==z['file'],f
   a=read(f);assert [s['id'] for s in a]==ids
   pred[str(f)]=dict(n=len(a),sha=sha(f),unfinished=sum(s['status'] not in ('ok','silent') for s in a))
 for p,folder in [('field','field'),('stress','panel')]:
  ids=[v['id'] for v in read(R/folder/(p+'.inputs.jsonl'))]
  for f in R.glob(p+'.*.jsonl'):
   g=read(f);assert [s['id'] for s in g]==ids
   pred[str(f)]=dict(n=len(g),sha=sha(f),unfinished=sum(s['status'] not in ('ok','silent') for s in g))
 for part,n in json.load(open(R/'cost.json')).items():
  f=R/(part+'.veto.jsonl')
  assert sha(f)==n['file']
  pred[str(f)]=dict(n=n['n'],sha=sha(f),unfinished=n['statuses'])
 checkpoints={p.name:dict(sha=sha(p),bytes=p.stat().st_size) for p in list(R.glob('*.resume'))+list(R.glob('*.pt'))}
 runs={p.stem:p.read_text().strip() for p in R.glob('*.rc')}
 assert all(runs[k]=='0' for k in 'primary challenge ablation hist field7 reload registry rivalprobe rivalfoil extraCTC caution warn reject activity'.split())
 audit=dict(score=score,predictions=pred,checkpoints=checkpoints,runs=runs,lock=sha(R/'selection.lock'),review=sha(R/'review7.py'))
 (R/'audit7.json').write_text(json.dumps(audit,indent=1,ensure_ascii=False))
 source=sorted([p for p in R.glob('*.py')]+list(R.glob('*.sh')))
 (R/'core7.sha256').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in source))
 selected='audit7.json selection.lock selection7.json release7.sha256 stress.sha256 core7.sha256 enrolled7.json table7.json speed.json historical.json reload7.json stress.json oracle.json missed.json cost.json active.json'.split()
 files=[R/name for name in selected]+list(R.glob('*.brief.json'))+list(R.glob('*.risk.json'))+list(R.glob('*.flags.json'))
 with zipfile.ZipFile(R/'runs7.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
  for x in files:z.write(x,x.name)
  for k in 'caching ctcfeat align duet2 ptr loc factory timedB primary challenge ablation hist field7 reload registry rivaltrain extraCTC caution warn reject activity scorecold scorefresh'.split():
   p=R/(k+'.log')
   if not p.exists():continue
   lines=[s for s in p.read_text().splitlines() if s.isascii() or s.startswith('[scan64]')]
   z.writestr('logs/'+p.name,'\n'.join(lines)+'\n')
  z.writestr('results.sha256',''.join(sha(f)+'  '+f.name+'\n' for f in files))
 print('results',len(pred),'checkpoints',len(checkpoints),'runs',runs,'archive',sha(R/'runs7.zip'))
if __name__=='__main__':bundle()
