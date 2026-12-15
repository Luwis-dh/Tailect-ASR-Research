from scan import *
import re,tarfile,sys
root=Path('/root/autodl-tmp')
dest=root/'tiantai_ready_1214'
out=Path('stage')
assert not dest.exists()
old=root/'天台方言'
src=Path('source')
if not src.exists():
 assert hashlib.file_digest(open('delta.tar.gz','rb'),'sha256').hexdigest()=='e161b022062c526b48056be021962fea8eb814e320ccbfda7426c5e5da65f0b2'
 with tarfile.open('delta.tar.gz') as t:t.extractall('unpacked',filter='data')
 Path('unpacked').rename(src)
checks=json.load(open(src/'checks.json'))
stats=json.load(open('oldstats.json'))
assert len(checks)==1082 and len(stats)==147593 and not stats.keys()&checks.keys()
for p,digest in checks.items():
 z=inspect(src/p)
 assert z[-1]==digest
 stats[p]=z
rows=list(map(json.loads,open(src/'manifest.jsonl')))
paths={x['audio'] for x in rows}
assert len(paths)==len(rows)==142035 and checks.keys()<=paths and paths<=stats.keys()
slices=stats.keys()-paths
print('removed',len(slices),sum(bool(re.search(r'_p\d+\.wav$',p)) for p in slices))
assert len(slices)==6640
groups=collections.defaultdict(list)
flags=collections.Counter()
for x in rows:
 p=x['audio'];dur,r,c,s,key,_=stats[p]
 assert p.startswith('audio/') and '..' not in Path(p).parts and not re.search(r'_p\d+\.wav$',p)
 assert x['text'].startswith('language Tiantai<asr_text>') and x['text'].split('<asr_text>')[-1].strip()
 assert (r,c,s)==(16000,1,2)
 if abs(dur-x['duration'])>.1:flags['duration_diff']+=1
 x['duration']=dur
 groups[key].append(x)
print('groups',len(groups),'multi',sum(len(g)>1 for g in groups.values()),'flags',flags)
out.mkdir(exist_ok=True)
files={}
def emit(name,x):
 if name not in files:files[name]=open(out/(name+'.jsonl'),'w')
 files[name].write(json.dumps(x,ensure_ascii=False)+'\n')
counts=collections.Counter();hours=collections.Counter()
for x in rows:
 p=x['audio'];sp=x['split'];sec=x['duration']
 g=groups[stats[p][4]]
 reason=None
 if len({y['text'] for y in g})>1:reason='label_conflict'
 elif x is not min(g,key=lambda y:['test','validation','train'].index(y['split'])):reason='duplicate'
 item={'audio':str(dest/p),'text':x['text']}
 emit('manifest',dict(x,audio=item['audio']))
 if reason:
  emit('excluded',dict(item,reason=reason,split=sp));counts[reason]+=1
  if p in checks:counts['new_excluded']+=1
 else:
  name=('long_' if sec>30 else '')+sp
  emit(name,item);counts[name]+=1;hours[name]+=sec/3600
  if p in checks:counts['new_used']+=1
  emit('active_manifest',dict(x,audio=item['audio'],list_name=name))
for f in files.values():f.close()
summary=dict(counts=counts,hours=hours,flags=flags,full=len(rows),removed=len(slices),new=len(checks))
print(summary)
(out/'summary.json').write_text(json.dumps(summary,indent=2))
for i,p in enumerate(paths):
 f=out/p;f.parent.mkdir(parents=True,exist_ok=True)
 target=(src if p in checks else old)/p
 if not f.exists():os.link(target,f)
 assert f.samefile(target)
 if i%40000==0:print('linked',i)
out.rename(dest)
print('DONE',dest)
