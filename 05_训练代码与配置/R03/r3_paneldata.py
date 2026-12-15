"""Construct ONLY development cards and masked split-audit metadata. No test, audio or sensitive calls exported."""
import os,json,random,hashlib,hmac,re,secrets,collections
from pathlib import Path as P
from unicodedata import normalize
def read(p):return json.loads(P(p).read_text())
def write(f,x):
 p=P(f);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,separators=(',',':')));tmp.replace(p)
A=P('runs/R02_audit'); V=read(A/'validation_private.json');T=read(A/'train_private.json')
assert len(V)==6234 and len(T)==129270
texts={x[4] for x in T}
root=P('runs/R03_panel');root.mkdir(exist_ok=True)
salt=root/'salt.bin'
if not salt.exists():
 with salt.open('xb') as f:f.write(secrets.token_bytes(32))
key=salt.read_bytes()
def hide(s):return hmac.digest(key,s.encode(),'sha256').hex()
def mix(which):
 rows=read(P('runs')/('R02_pressure'+which)/'design_private.json')
 return [int(i.split('-')[1]) for x in rows if x['id'].startswith('mix') for i in x['inputs']]
def speaker(x):
 s=str(x[5] or '').strip().lower()
 return hide('s'+s) if s and 'unknown' not in s and s not in ['unk','none','未知','null','-'] else None
def known(path):
 return {x['id']:x for x in map(json.loads,P(path).open())}
q=known('runs/R02_lastdev/release.jsonl');p=known('runs/R02_mid/v51.jsonl')
assert len(q)==487 and p.keys()==q.keys() and all(re.fullmatch('validation-[0-9]+',s) for s in q)
other=set()
for folder in ['R02_probe','R02_mid','R02_lastdev','R02_context','R02_pressure','R02_pressure_final','R02_smoke']:
 for f in (P('runs')/folder).glob('*.jsonl'):
  for l in f.open():
   x=json.loads(l);ident=str(x.get('id',''))
   if re.fullmatch('validation-[0-9]+',ident):other.add(int(ident.split('-')[1]))
safe=dict(validation_sha256=read(A/'dev.json')['validation']['sha256'],mix_d02=mix(''),mix_final=mix('_final'),other=sorted(other),rows=[[x[0],x[1],x[2],speaker(x),None,hide('t'+x[4]),x[4] in texts] for x in V])
write(root/'safe.json',safe)
items=[];rng=random.Random(3502)
def norm(t):return re.sub(r'[^\w]+','',normalize('NFKC',t.lower()))
for k in sorted(p):
 x,y=p[k],q[k];i=int(k.split('-')[1]);r=V[i-1];g=x['group']
 if g not in ('magic','luyin','scene','yubao_sentence','ttrjs','douyin'):continue
 assert r[0]==i and g==y['group']==r[1] and x['ref']==y['ref']
 s=x['ref']+x['hyp']+y['hyp']
 if re.search(r'\d{3,}|[县镇村市弄局警报路住院号楼区]|街道|公司|联系方式|地址|电话|身份证|手机号|报警|微信|派出所|转账|密码|救命|诈骗|公安|接警|银行卡|[一二三四五六七八九零幺]{6}',s):continue
 if not 0.8<=r[2]<=22 or any(len(t)>125 for t in (x['hyp'],y['hyp'],x['ref'])):continue
 diff=norm(x['hyp'])!=norm(y['hyp'])
 if not diff and rng.random()>.14:continue
 flip=rng.random()<.5
 pair=[(x['hyp'],'V5.1'),(y['hyp'],'R02')]
 if flip:pair.reverse()
 items.append(dict(id=hide('card'+k)[:24],source=g,seconds=round(r[2],4),a=pair[0][0],model_a=pair[0][1],b=pair[1][0],model_b=pair[1][1],ref=x['ref'],pcm=r[3],index=i))
rng.shuffle(items)
# Present distinct sources in turn.
groups=collections.defaultdict(list)
for x in items:groups[x['source']].append(x)
ordered=[]
while any(groups.values()):
 names=list(groups);rng.shuffle(names)
 for name in names:
  if groups[name]:ordered.append(groups[name].pop())
assert len(ordered)>10
write(root/'cards.json',ordered)
print('[SAFE]',len(V),len(safe['mix_d02']),len(safe['mix_final']),len(other))
print('[PANEL]',len(ordered),dict(collections.Counter(x['source'] for x in ordered)))
for n in ('safe.json','cards.json'):
 f=root/n;print(n,f.stat().st_size,hashlib.sha256(f.read_bytes()).hexdigest())
