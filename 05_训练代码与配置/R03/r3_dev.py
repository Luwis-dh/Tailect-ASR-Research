"""Independent development generation at a specific verified step. No test/holdout file modes."""
from pathlib import Path as P
import re,json,argparse,time,sys,hashlib
import accept as ac
import R02_metrics as m
from safetensors import safe_open
Root=P('runs')
def read(p):return json.loads(P(p).read_text())
def checkpoint(tag,step='best'):
 assert re.fullmatch('R03_E[a-zA-Z0-9_]+',tag)
 out=Root/tag;cfg=read(out/'config.json')
 assert cfg['data']['root_adapter']=='381d237960c159adf89d14a66a012520c09c6bd03122b70bceb0cf6efac062ec'
 if step in ('best','latest'):
  pointer=read(out/('best_proxy.json' if step=='best' else 'latest.json'))
  path=out/pointer['path'];assert pointer['verified_reload']
  assert read(path/'checksums.json')==pointer['hashes']
 else:path=out/'checkpoints'/('step-%08d'%int(step))
 assert path.resolve().parent==(out/'checkpoints').resolve()
 f=path/'adapter.safetensors'
 d=read(path/'checksums.json')
 assert ac.digest(f)==d[f.name]
 with safe_open(str(f),framework='pt',device='cpu') as h:info=h.metadata()
 assert info['format']=='R03-expanded-scale2'
 assert info['base_sha256']==hashlib.sha256(json.dumps(cfg['base'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
 return f,dict(tag=tag,step=int(info['step']),signature=info['signature'],sha256=d[f.name])
def factory(tag,step='best',extra=None):
 if extra is not None:step='best'
 path,ident=checkpoint(tag,step)
 print('[CHECKPOINT]',ident)
 w=ac.merge(ac.load(ac.B),path)
 return ac.Engine(wrapper=w,cfg=read('policy.json'))
def save(f,data):ac.write(f,data)
def compare(files,boot):
 # Keep comparisons paired by recording, using prior full train-list match for all
 # systems. Exact candidate-specific exposure is reported separately.
 rows={k:m.read_file(p) for k,p in files.items()}
 orig={x['id']:x['in_source_train'] for x in map(json.loads,P(files['new']).open())}
 for g in rows.values():
  for k,v in g.items():
   assert k.startswith('validation-')
   v['seen']=orig[k]
 ks=m.check_pairs(rows)
 assert len(ks)==487
 scores={v:{k:m.score(g[k]) for k in ks} for v,g in rows.items()}
 res=dict(n=len(ks),boot=boot,seed=3512,seen='official_train_text_match',hashes={k:ac.digest(v) for k,v in files.items()},models={},paired={})
 subsets=m.make_sets(ks,rows['new'])
 for tag,g in rows.items():
  o=m.aggregate(ks,g,scores[tag],True);res['models'][tag]=dict(overall=o,subsets={k:m.aggregate(ids,g,scores[tag]) for k,ids in subsets.items()})
  c=o['counts'];s=o['rates']
  print('[DEV]',tag,round(s['cer'],6),{j:c[j] for j in ('delete','insert','drop6','neg_miss','number_miss','fact_miss','correction_miss','echo','failed')})
 for old in ('v51','r02','base','ce'):
  if old in rows:res['paired']['new_minus_'+old]=m.paired(ks,'new',old,rows,scores,boot,3512)
 return res
def main():
 p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('--step',default='best');p.add_argument('--boot',type=int,default=500)
 p.add_argument('--dry',action='store_true');a=p.parse_args()
 assert __debug__
 if a.dry:
  compare(dict(new=Root/'R02_lastdev/release.jsonl',base=Root/'R02_mid/base.jsonl',v51=Root/'R02_mid/v51.jsonl',r02=Root/'R02_lastdev/release.jsonl'),0)
  return
 path,ident=checkpoint(a.tag,a.step)
 out=Root/(a.tag+'_dev_'+a.step)
 out.mkdir(exist_ok=True)
 rows=ac.roster('validation','dev',3600,480)
 ids=[r['id'] for r in rows];assert len(set(ids))==len(ids)==487
 selected=out/'binding.json'
 cfg=dict(model=ident,engine=ac.digest('engine.py'),config=ac.digest('policy.json'),accept=ac.digest(ac.__file__),driver=ac.digest(__file__),metrics=ac.digest(m.__file__),mode='batch',selection=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
 if selected.exists():assert read(selected)==cfg and read(out/'ids.json')==ids
 else:
  assert not list(out.glob('*.jsonl'))
  save(out/'ids.json',ids);save(selected,cfg)
 model=factory(a.tag,a.step)
 file=out/'new.jsonl'
 ac.execute(model,rows,'batch',file);ac.inspect_result(file,rows)
 del model;ac.torch.cuda.empty_cache()
 files=dict(new=file,base=Root/'R02_mid/base.jsonl',v51=Root/'R02_mid/v51.jsonl',r02=Root/'R02_lastdev/release.jsonl')
 if a.tag=='R03_E1' and (Root/'R03_E0_dev_best/summary.json').exists():files['ce']=Root/'R03_E0_dev_best/new.jsonl'
 summary=compare(files,a.boot)
 save(out/'summary.json',dict(**summary,configuration=cfg))
 print('[DONE]',out)
if __name__=='__main__':main()
