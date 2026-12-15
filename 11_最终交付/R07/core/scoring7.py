"""Uses previously fixed scorers. New diagnostics do not reassign held-out labels."""
import sys,json,subprocess,hashlib
from collections import Counter
from pathlib import Path
R=Path('R07');O=Path('R06')
def rows(f):return list(map(json.loads,open(f)))
def plans(p,subset):
 if p in ('cold','coldold'):
  names=['V51','only64','R07','wrong']
 elif p in ('fresh','foil'):names=['V51','R06','tutor','R07','wrong']
 elif p in ('transfer','general'):names=['V51','F1','R06','tutor','R07']
 elif p=='reserve':names=['V51','R06','tutor','R07','wrong']
 else:names=['V51','trialA','timedB','timedC']
 files={k:((O if k in ('V51','F1','R06','tutor') and p in ['transfer','reserve','general','dev','lock'] else R)/(p+'.'+k+'.jsonl')) for k in names}
 if subset:files={k:v for k,v in files.items() if v.exists()}
 assert 'R07' in files or p in ['dev','lock']
 assert all(f.is_file() for f in files.values())
 return files
def score(p,sub=False):
 files=plans(p,sub)
 path=R/(p+('.pre' if sub else '.final')+'.json')
 if not path.exists():
  name='coldscore7' if p.startswith('cold') else 'score7'
  subprocess.run([sys.executable,'-B','R07/panel/'+name+'.py',p]+[k+'='+str(f) for k,f in files.items()]+['--out',str(path)],check=True)
 blob=json.load(open(path));g=rows((O if p in ('dev','lock','reserve','transfer','general') else R)/'panel'/(p+'.gold.jsonl'))
 out={}
 for k,v in blob['models'].items():
  f=files[k];assert v['file']==hashlib.sha256(f.read_bytes()).hexdigest()
  pred=rows(f);assert [x['id'] for x in pred]==[x['id'] for x in g]
  activity=Counter()
  for z,t in zip(pred,g):
   activity['active']+=any(a['used'] for a in z.get('hits',[]))
   activity['flagged']+='[' in z['text'];activity['silent']+=z['status']=='silent'
   activity['unfinished']+=z['status'] not in ('ok','silent')
   for label,fun in [('all',lambda a:True),('change',lambda a:a['used']),('maybe',lambda a:a['reason']=='近音待听')]:
    terms={a['word'] for a in z.get('hits',[]) if fun(a)}
    activity[label+'_shown']+=len(terms);activity[label+'_inref']+=sum(w in t['ref'] for w in terms)
    activity[label+'_written']+=sum(w in z['text'] for w in terms)
    if t.get('target') and t['target'] in terms:activity[label+'_decoy']+=1
  if p.startswith('cold'):
   out[k]=dict(**v,activity=activity)
  else:
   x=v['scan64']
   out[k]=dict(all=x['all'],cohort=x['cohort'],paired=x.get('paired',{}),words=x['words'],groups=v['groups'],sha=v['file'],activity=activity)
 prefix='.prebrief.' if sub else '.brief.'
 (R/(p+prefix+'json')).write_text(json.dumps(out,ensure_ascii=False))
if __name__=='__main__':
 for p in sys.argv[1:]:
  if p!='pre':score(p,'pre' in sys.argv)
