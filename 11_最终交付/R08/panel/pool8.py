"""R08 only. Read authorized train/validation metadata and report aggregate capacity.
No ASR prediction and no test split. Run in tt_asr_R01 with env.sh and CUDA hidden."""
import sys,os
from pathlib import Path
sys.path.insert(0,str(Path('R07/panel').resolve()))
from pool7 import *
ROOT8=Path('R08/panel')
NATIVE={'luyin','ttrjs','douyin','scene'}
SOURCES=NATIVE|{'magic'}
SENSITIVE=re.compile(r'电话|号码|微信号|身份证|住址|地址|账号|联系|报警|密码|银行卡|派出所|[零〇一二三四五六七八九幺0-9]{6}')
CJK=re.compile(r'[\u4e00-\u9fff]+')
def prep(use_cached=False):
    m,g,sp,learn,four,short,old,r05,r03=setup()
    assert len(learn)==15195
    voice={g[i] for i in learn}
    audio,_,q=vocab()
    audio.update({offset+i:r['audio'] for i,r in enumerate(rows(Path('../tiantai_ready_1214/validation.jsonl')),1)})
    bypath={v:k for k,v in audio.items()}
    upstream=Path('runs/R03_F1/schedule.json')
    assert sha(upstream)==json.load(open(upstream.parent/'config.json'))['data']['schedule']
    plan=json.load(open(upstream))
    ids={z[1][0] for z in plan if z[0]=='single'}
    assert ids=={i for i in m if i<offset}
    del plan
    reserve={key(z['id']) for z in rows(P/'reserve.inputs.jsonl')}
    census={z['id'] for p in Path('R06').glob('census_*.wav.json') for z in json.load(open(p))}
    entries={key(z['id']) for z in rows(P/'entries.inputs.jsonl')}
    other={z['id'] for z in rows(P.parent/'learn.jsonl') if z['id'] in m}
    extra=[z for z in rows(Path('R04/natural/gold.jsonl')) if z['id'].startswith('long_train-')]
    block=other|four|short|reserve|census|old|r03|entries|r05
    assert len(block)==54618 and block<=set(m)
    lock={offset+int(i) for i in open('runs/R03_partition/lock.ids')}
    print('[PRIOR] R07 pre',len(block),'R03 lock',len(lock),'extra',len(lock-block),flush=True)
    block.update(lock)
    u7={}
    for f in sorted(list(D.glob('*.inputs.jsonl'))+list(D.glob('*.refs.jsonl'))+list(Path('R07/field').glob('*.inputs.jsonl'))):
        s={bypath[z['audio']] for z in rows(f) if z['audio'] in bypath}
        u7[f.name]=s
        print('[PRIOR]',f.name,'IDs',len(s),'R03 lock',len(s&lock),'R03 F1',len(s&ids),'new',len(s-block))
        block.update(s)
    assert block<=set(m)
    past={m[i][4] for i in block}|{norm(z['ref']) for z in extra}
    pcms={m[i][3] for i in block}|{z['pcm'] for z in extra}
    near=near_check(past)
    print('[POOL]',len(m),'block',len(block),'train/validation remains',sum(i<offset for i in m if i not in block),sum(i>=offset for i in m if i not in block),'train voices',len({g[i] for i in learn if i in sp}),'held voices',len(set(sp.values())-voice),flush=True)
    choices=[];atmost=[];strict=[]
    fp=h(repr([(i,m[i][3],m[i][4],g[i],i in block,i in learn) for i in sorted(m)]))
    fp+=h(repr(sorted((z['pcm'],norm(z['ref'])) for z in extra)))+sha(Path(__file__))
    cf=ROOT8/'eligible.private.ids'
    if use_cached and cf.exists():
        cached=cf.read_text().splitlines()
        assert cached[0]==fp
        strict=list(map(int,cached[1:]))
        assert len(set(strict))==len(strict) and not set(strict)&block
        return dict(m=m,g=g,sp=sp,audio=audio,q=q,learn=learn,voice=voice,block=block,past=past,pcms=pcms,strict=strict)
    for i in sorted(set(m)-block):
        _,s,d,p,t,*_=m[i]
        if (s not in SOURCES or p in pcms or not 0.5<=d<=30 or not 0.75<=len(t)/d<=8 or
            len(t)<2 or SENSITIVE.search(t) or (s=='magic' and i not in sp)): continue
        choices.append(i)
        if t in past:continue
        atmost.append(i)
        # For a nonidentical string of length 2/3, one change costs >= 1/4.
        if len(t)>=4 and near(t):continue
        strict.append(i)
    print('[POOL] clean exact',len(atmost),'near',len(strict),'sources',Counter(m[i][1] for i in strict),'val',sum(i>=offset for i in strict),'known_unseen',sum(i in sp and g[i] not in voice for i in strict))
    blob=fp+'\n'+''.join(str(i)+'\n' for i in strict)
    if cf.exists():assert cf.read_text()==blob
    else:
        with cf.open('x') as f:f.write(blob)
    return dict(m=m,g=g,sp=sp,audio=audio,q=q,learn=learn,voice=voice,block=block,past=past,pcms=pcms,choices=choices,strict=strict)
def ngrams(t,k):
    return {t[j:j+k] for j in range(len(t)-k+1)}
def main():
    x=prep()
    m,g,sp,audio,q,learn,voice,block,strict=map(x.get,('m','g','sp','audio','q','learn','voice','block','strict'))
    seen7={r['ref'] for part in ('fresh','foil','cold','coldold','stress') for r in rows(D/(part+'.gold.jsonl'))}
    print('[RAW] allowed',Counter(m[i][1] for i in m if i<offset),'held voices',Counter(m[i][1] for i in m if i<offset and g[i] not in voice))
    print('[SHORT]',Counter((len(m[i][4]),m[i][1]) for i in strict if len(m[i][4])<=5))
    for k in (2,3,4,5):
        learnt=set().union(*(ngrams(m[i][4],k) for i in learn))
        earlier=set().union(*(ngrams(m[i][4],k) for i in block))
        n=defaultdict(list);short=defaultdict(list)
        for i in strict:
            t=m[i][4]
            if len(t)==k and CJK.fullmatch(t):short[t].append(i)
            for w in ngrams(t,k)-learnt:
                if CJK.fullmatch(w):n[w].append(i)
        for mode in ('isolated','prefix','any','any_noprior'):
            r=Counter()
            for w,ii in n.items():
                if len(ii)<2 or mode=='any_noprior' and w in earlier:continue
                qv=[i for i in ii if len(m[i][4])>=max(6,k+2)]
                possibles=short[w] if mode=='isolated' else [i for i in ii if m[i][4].startswith(w) or m[i][4].endswith(w)] if mode=='prefix' else ii
                seeds=[i for i in possibles if i in sp and g[i] in voice]
                if not seeds:continue
                other=[i for i in qv if i in sp and g[i] not in voice and m[i][4] not in {m[j][4] for j in seeds}]
                more=[i for i in qv if i not in sp]
                if other:
                    r['terms']+=1;r['pairs']+=len(other)
                    if len(set(g[i] for i in other))>=2 and len(set(m[i][4] for i in other))>=2:
                        r['terms2']+=1;r['pairs2']+=len(other)
                    if len(set(g[i] for i in other))>=3 and len(set(m[i][4] for i in other))>=3:
                        r['terms3']+=1;r['pairs3']+=len(other)
                if more:r['nonmagic_terms']+=1;r['nonmagic_pairs']+=len(more)
            print('[COLD]',k,mode,r,flush=True)
        rm={w:sum(w in m[i][4] for i in learn) for w in q if len(w)==k}
        r=Counter()
        for w,exposure in rm.items():
            ii=[i for i in strict if w in m[i][4]]
            other=[i for i in ii if i in sp and g[i] not in voice]
            if not other:continue
            r['<='+str(min(10,exposure))]+=1
        print('[OLD]',k,r,flush=True)
if __name__=='__main__':main()
