"""Offline integrity and arithmetic checks. Uses Python 3.10+ standard library only."""
from pathlib import Path
import argparse,ast,hashlib,json,math,re,sys,zipfile
D=Path(__file__).resolve().parent
if not __debug__:raise SystemExit('Do not use python -O')
def read(name):
 f=D/name
 assert f.parent==D and not f.name.startswith('private_')
 return f.read_bytes()
def sha(name):return hashlib.sha256(read(name)).hexdigest()
def get(name):return json.loads(read(name+'.json'))
def same(a,b):
 assert math.isclose(a,b,abs_tol=4.e-7),(a,b)
def manifest(name):
 names=set()
 for line in read(name).decode('utf8').splitlines():
  sig,f=line.split('  ',1)
  assert f not in names and sha(f)==sig,f
  names.add(f)
 return names

def provenance():
 lock='statslock.sha256'
 assert sha(lock)=='118512d238d9715970193d1d1699a5ad7f0fa1d7941fd0421bdf5243f930d300'
 assert len(manifest(lock))==11
 for key,k in [('prototype8','software'),('selection8','sources'),('oldplan8','sources')]:
  for f,d in get(key)[k].items():assert d==sha(f),f
 spec=get('spectrum8r2')
 assert (spec['program'],spec['protocol'],spec['input'])==tuple(map(sha,['pcspect8.py','spectrum8.md','selection8.json']))
 assert get('oldmetrics8')['lock']==sha(lock)
 for key,mapping in {
 'components8':{'source':'pcgraph8.py','scored':'oldmetrics8.json'},
 'source8':{'program':'pcsource8.py','pairs':'bg_old.json'},
 'extension8':{'code':'pcexpand8.py','design':'newword8.md'},
 'cpu8':{'program':'pccpu8.py'},
 'oldgrowth8':{'version':'pcoldtrial8.py','arrays':'cpu8.json','plan':'extension8.json'},
 'positions8':{'source':'oldgrowth8.json','program':'pcposition8.py','rule':'position8.md'},
 'text8':{'plan':'beforetext8.md','software':'pctext8.py','original':'oldgrowth8.json'},
 'override8':{'program':'pcoverride8.py','rules':'override8.md'},
 'matched8':{'program':'pcmatch8.py','design':'match8.md','source':'hazard8.json'},
 'review8':{'program':'pcreview8.py','design':'review8.md','training':'bg_old.json'},
 }.items():
  for k,f in mapping.items():assert get(key)[k]==sha(f),(k,f)
 h=get('hazard8')['source']
 assert h['program']==sha('pchazard8.py') and h['pre']==sha('hazard8.md')
 assert h['scores']==get('oldgrowth8')['scores'] and h['background']==get('bg_old')['sha']
 assert get('cpu8')['input']==get('extension8')['plan']
 for z in D.glob('*.zip'):
  with zipfile.ZipFile(z) as f:
   assert f.testzip() is None and len(set(f.namelist()))==len(f.namelist())
   for n in f.namelist():
    assert n.endswith('.json') and f.read(n)==read(n),(n,z.name)
 for f in D.glob('*.py'):ast.parse(read(f.name).decode('utf8'),filename=f.name)
 src=read('review8.template.html').decode('utf8')
 for z in ('proxy','cold'):
  assert z in get('review8')['results']
 obj={key:{level:v[level]['tables']['all'] for level in ('full1','full10')} for key,v in get('review8')['results'].items()}
 view=src.replace('@@DATA@@',json.dumps(obj,sort_keys=True,separators=(',',':'))).replace('@@SHA@@',sha('review8.json')[:16])
 assert view.encode('utf8')==read('备选纠错.html')
 print('OK original lock, script and result hashes, archives, offline page and Python syntax')

def internal(modes):
 plan=get('selection8')
 assert (plan['panels']['lex']['n'],plan['panels']['triplet']['n'])==(328,543)
 for m in ['old',*modes]:
  bg=get('bg_'+m);bt=get('bias_'+m)
  assert bg['design']==sha('bias8.md') and bg['program']==sha('pcbias8.py')
  assert bt['code']==sha('pcbstat8.py') and bt['background']==sha('bg_'+m+'.json')
  if m=='old':continue
  x=get('metrics_'+m);y=get('length_'+m);z=get('hybrid_'+m)
  assert x['recipe']==sha('statslock.sha256') and x['plan']==plan['sha']
  assert x['scores']==z['scores']==y['sources']['private_'+m+'.npz']
  assert y['sources']['private_spectrum.npz']==get('spectrum8r2')['private']
  for f in ['length8.md','pclength8.py']:assert y['sources'][f]==sha(f)
  assert z['summary']==sha('metrics_'+m+'.json') and z['program']==sha('pchybrid8.py') and z['plan']==sha('hybrid8.md')
  for q,n,t in [('lex',328,'lex'),('trio',543,'near')]:
   tab=x['tables'][q];v=tab['all']['means']
   assert tab['all']['n']==tab['first']['n']+tab['last']['n']==n
   for k in ['both','hit','paired','z_gap_hit']:
    same(v[k],sum(tab[s]['means'][k]*tab[s]['n'] for s in ['first','last'])/n)
   same(v['both'],bt['result'][t]['independence']['both_actual'])
   same(v['z_gap_hit'],v['z_fixedS_hit']-v['z_fixedD_hit'])
   if q=='lex':
    same(v['hit'],z['values']['all']['means']['base_hit'])
    if m!='inside':same(v['wav_gap_hit'],v['wav_fixedS_hit']-v['wav_fixedD_hit'])
   else:
    same(v['gap_both'],v['far_both']-v['both'])
    same(v['gap_anchor'],y['result']['all']['means']['gap'])
  if m!='inside':
   a=get('gpu8')
   assert a['feature']==x['feature']==z['checks']['feature']
   assert x['previous']==get('metrics_inside')['scores']
   assert z['checks']['direct']<.0003
  print('OK',m,'328 pairs, 543 triples, directional and marginal identities')
 if 'cut' in modes:
  a=get('gpu8')
  for k,f in [('program','pcvalid8.py'),('protocol','clip8.md'),('generator','pcclip8.py')]:assert a[k]==sha(f)
  assert a['shape']==[5882,2,16,384]
  for k in ['n','accepted','different','tighter']:
   assert a['counts']['all'][k]==sum(a['counts'][v][k] for v in ('lex','triplet','mix'))

def old():
 x=get('oldgrowth8')['result']['cpu']['valid'];p=get('positions8')['tables'];u=p['all'];t=get('text8')['tables']['all']
 assert u['n']==x['queries']==t['n']==sum(p['exposure_counts'])==51
 assert u['original']==x['sums']['base']==t['first']==17
 assert u['AB']==x['sums']['pairAB']==t['beforeB']==32
 assert u['AC']==x['sums']['pairAC']==t['beforeC']==36
 assert u['AB']-u['Conly']==u['AC']-u['Bonly']==30
 assert t['guard_seen']+t['guard_rescued']==t['guard_oracle']==38
 for label,total in [('proxy',201),('cold',84)]:
  for z in get('override8')['results'][label].values():
   for row in z['results'].values():
    assert row['gold']==total and row['after']==row['before']+row['gain']-row['loss']
    assert row['writtenRight']+row['writtenWrong']==row['edits']
 o=get('override8')['results']['proxy']['gridB']['results']['direct']
 assert [o[k] for k in ('writtenRight','writtenWrong','better','worse','delta')]==[31,275,28,253,442]
 print('OK 51 queries, 38 two-source hits, all force-write checks')

def hazard():
 d=get('hazard8');z=get('matched8');t=get('review8')['results']
 n=d['counts'];assert n['one']+n['no']+n['many']==615
 c=d['result']['one'];assert c['n']==189
 for u in [c['rank'],*[o['joint'] for o in c['alert'].values()]]:
  assert all(i<=j for i,j in zip(u['any'],u['any'][1:]))
  for j in range(len(d['order'])):
   same(u['any'][j],u['only_here'][j]+u['only_else'][j]+u['both'][j])
   same(u['any'][j],u['here'][j]+u['elsewhere'][j]-u['both'][j])
 for key in ['full1','full10']:
  for part in ['one','empty']:
   r=z['checks'][key][part]
   count=t['proxy'][key]['tables'][part]['exists']['initial_error']
   assert count==r['count']
   seq=d['result'][part]['alert'][key]
   same((seq['joint']['any'] if part=='one' else seq)[-1],r['alarm']/r['n'])
  for panel in t.values():
   for section in panel[key]['tables'].values():
    for row in section.values():
     assert row['initial_hit']+row['initial_error']==row['events']
     assert row['flagged_hit']+row['flagged_error']==row['flagged']
     assert row['kept_hit']+row['kept_error']+row['flagged']==row['events']
 a=z['results']['full1']
 assert a['same']['n']==a['same']['actual']['oneChange']==9 and a['other']['actual']['oneChange']==0
 print('OK 189 single-target and 420 empty rows, alert partitions, review costs')

def short_clips():
 b=get('bounds8');s=get('single8');p=get('replay8')
 assert b['feature']==s['sources']['private_isolated.npz']==p['sources']['private_isolated.npz']==get('gpu8')['feature']
 assert b['accepted']==542 and b['program']==sha('pcbounds8.py') and b['checks']==sha('singlefix8.md')
 for obj in [s,p]:
  for k,x in obj['sources'].items():
   if not k.startswith('private_'):assert x==sha(k),k
 for k,row in b['counts'].items():
  assert row['energy_trim']==row['cut_both']+row['energy_only']
  assert row['frame_trim']==row['cut_both']+row['frame_only']==row['changed']+row['same_despite_frame']
  assert row['changed']==get('gpu8')['counts'][k]['different']
 for k in b['counts']['all']:
  assert b['counts']['all'][k]==sum(b['counts'][t][k] for t in ('lex','triplet','mix'))
 assert s['sampling']['registered']==p['distribution']['all']==560
 assert s['sampling']['copies']==p['distribution']['first']==80
 assert p['distribution']['followup']==480
 for k in ['cut','trim']:
  u=s['result'][k];v=p['result'][k]
  same(u['cosine']['all']['mean'],v['cosine']['all']['AD']['mean'])
  same(u['cosine']['one_fixed']['mean'],v['cosine']['first']['AB']['mean'])
  same(u['cosine']['native_batch']['mean'],v['cosine']['first']['CD']['mean'])
  for name,item in v['scores'].items():
   orig=u['scores'][name]
   assert item['questions']==orig['queries']==160
   assert item['n']==orig['n']==40
   assert item['flips']['AD']==orig['changed']==orig['won']+orig['lost']
   assert item['onDisagreement']['ba_cd']<=item['flips']['AD']
   for key in ['hit','both','anchor']:
    same(item['table']['A'][key],orig['cpu'][key])
    same(item['table']['D'][key],orig['original'][key])
 names=[]
 for n in sorted(f.name for f in D.iterdir() if f.name.isascii()):
  if (n.startswith('pc') and n.endswith(('.py','.sh')) or n.endswith(('.md','.sha256')) or
      n.endswith('.json') and n!='spectrum8.json' and not n.startswith('private_') or
      n.startswith(('pcphase','pchazard')) and n.endswith('.zip')):
   names.append(sha(n)+'  '+n+'\n')
 assert len(names)==91 and hashlib.sha256(''.join(names).encode()).hexdigest()=='1fbe4757a5b7a9328d95b52889f53030e5f6ecfae45be8f038580460c85cbd2a'
 print('OK 5,882 boundaries, 560 solo clips, four preprocessing paths and 91 matching files')

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument('--base',action='store_true',help='Only pre-GPU checks')
 args=ap.parse_args()
 provenance();internal(['inside'] if args.base else ['inside','cut','trim']);old();hazard()
 if args.base:return
 short_clips()
 files=manifest('SHA256SUMS')
 for m in D.glob('*.md'):
  assert m.name in files,m.name
  for link in re.findall(r'\]\(([^)]+)\)',m.read_text(encoding='utf8')):
   if link.startswith('../'):continue
   assert link in files,(m,link)
 print('OK',len(files),'delivered files and local Markdown links')
if __name__=='__main__':main()
