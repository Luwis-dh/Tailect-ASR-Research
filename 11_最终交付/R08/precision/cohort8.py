"""Identify R07's already-opened, non-call fresh row gains. No model inference here."""
from pathlib import Path
import json,hashlib,sys,os
from collections import Counter
import soundfile as sf
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parents[1]/'R07'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return [json.loads(l) for l in open(p)]
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def save(path,obj):
    b=(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1,sort_keys=True)+'\n').encode()
    if path.is_file():assert path.read_bytes()==b
    else:
        with open(path,'xb') as f:f.write(b)
    print('[OUTPUT]',path.name,len(b),sha(path))
def cohort():
    os.umask(0o077)
    assert Path.cwd().resolve()==OLD.parent
    sys.path.insert(0,str(OLD/'panel'))
    import score7 as scoring
    inputs=OLD/'panel/fresh.inputs.jsonl'
    gold=OLD/'panel/fresh.gold.jsonl'
    g=read(gold)
    assert len(g)==1982 and all(d['part']=='fresh' and d['source'] in {'magic','scene','ttrjs','luyin','douyin'} for d in g)
    obs=read(inputs);assert all(set(r)=={'audio','id'} for r in obs)
    assert [r['id'] for r in obs]==[r['id'] for r in g]
    durations=[sf.info(r['audio']).frames for r in obs]
    order=sorted(range(len(g)),key=durations.__getitem__);loc={i:divmod(k,16) for k,i in enumerate(order)}
    lookup={r['id']:i for i,r in enumerate(obs)}
    assert len(lookup)==len(obs)
    raw={};summary={};script={}
    for name in ('V51','R07'):
        z=read(OLD/f'fresh.{name}.jsonl');v=[r for r in read(OLD/f'one.{name}.jsonl') if r['part']=='fresh']
        if name=='V51':selected=[lookup[r['id']] for r in v]
        assert len(v)==103 and selected==[lookup[r['id']] for r in v]
        assert [t['id'] for t in z]==[t['id'] for t in obs]
        r=[g[i] for i in selected];plan=scoring.mk(r)
        for mode,q in [('batch',[z[i] for i in selected]),('one',v)]:
            key=mode+'_'+name
            raw[key]=q
            hy=[scoring.norm(t['text']) for t in q]
            summary[key]=scoring.this(r,plan,hy)
            script[key]=list(map(digest,hy))
    rows=[];cohort=Counter()
    def top(i):
        m,j=loc[i];b=order[m*16:(m+1)*16];n=durations[i]
        out=dict(group=m,index=j,frames=n,span_max=durations[b[-1]],n=len(b))
        return out
    def mel(n,m):return min(m//160,(n+159)//160)
    def enc(n):return (n%100+7)//8+n//100*13
    rows_all=[]
    for j,i in enumerate(selected):
        z=top(i);n=z['frames'];m=z['span_max']
        changed={k:script['one_'+k][j]!=script['batch_'+k][j] for k in ('V51','R07')}
        c=dict(changed,mel=mel(n,n)!=mel(n,m),encoder=enc(mel(n,n))!=enc(mel(n,m)),split=n>25*16000 and m<=30*16000,padded=enc(mel(n,m))<enc(mel(m,m)))
        rows_all.append(c)
        for w in sorted(summary['batch_R07'][j]['extended']-summary['batch_V51'][j]['extended']):
            old=w in summary['one_V51'][j]['extended'];new=w in summary['one_R07'][j]['extended']
            how=('both' if old and new else 'neither' if not old and not new else 'kept' if new else 'opposite')
            cohort[how]+=1
            rows.append(dict(**z,idx=i,word=w,result=how,bits=c,
                  hash={k:script[k][j] for k in script}))
    assert cohort==Counter(kept=27,both=5,neither=3)
    # Eight discontinuities and eight matched stable controls. Match to distinct closest durations.
    cases=[];used=set()
    for lost in sorted([x for x in rows if x['result']!='kept'],key=lambda x:x['idx']):
        choices=[x for x in rows if x['result']=='kept' and x['idx'] not in used and x['frames']<=25*16000]
        ctrl=min(choices,key=lambda x:(abs(lost['frames']-x['frames']),x['idx']))
        used.add(ctrl['idx'])
        cases.extend([lost,ctrl])
    public=[]
    for j,q in enumerate(cases):
        q['code']=('D' if j%2==0 else 'C')+str(1+j//2)
        public.append(dict(code=q['code'],word=q['word'],result=q['result'],seconds=round(q['frames']/16000,4),
            early=q['bits'],batch_n=q['n'],mel1=mel(q['frames'],q['frames']),melN=mel(q['frames'],q['span_max'])))
    assert len({z['idx'] for z in cases})==len(cases)
    fprint={str(p.relative_to(OLD.parent)):sha(p) for p in [inputs,gold,OLD/'panel/score7.py',OLD/'auto/parser7.py',OLD/'auto/engine.py',OLD/'auto/nets.py',OLD/'bench7.py']+[OLD/f'{p}.{key}.jsonl' for p in ('fresh','one') for key in ('V51','R07')]}
    details={}
    for key in ('mel','encoder','split','padded'):
        for bit in (False,True):
            q=[z for z in rows_all if z[key]==bit]
            details[key+str(int(bit))]=dict(n=len(q),V51=sum(r['V51'] for r in q),R07=sum(r['R07'] for r in q),any=sum(r['R07'] or r['V51'] for r in q))
    print('[COUNTS]',dict(cohort),details)
    print('[CASES]',[(z['code'],z['word'],z['result'],z['seconds'],z['early']) for z in public])
    save(ROOT/'detail.private.json',dict(cases=cases,groups=order,files=fprint))
    save(ROOT/'cohort.json',dict(cases=public,totals=cohort,table=details,files=fprint,script=sha(__file__)))
if __name__=='__main__':cohort()
