"""Frozen retrospective proxy scorer. Raw refs, predictions and linked review items stay remote."""
from build import *
import argparse,numpy as np
# Review made using reference contexts alone, before access to hypotheses.
DROP={'v2452':'一幅 开水','v6233':'后天','v4713':'上学','v5275':'开水','v5090':'打工','v2730':'上学','l154':'前天'}
SENSE={'v3371':'奶奶','v5316':'姐姐','v5871':'姐姐','v1526':'哥哥','v5541':'筷子','l68':'爸爸','l76':'哥哥','l51':'鼻子','l137':'豆腐'}
# Extra weak factual checks: each phrase group must match at least one alternative.
CONTEXT={
'v285':['不帮|没帮|不替|没替','老婆|妻子|媳妇|太太','拿|提|拎','行李'],
'v138':['上午|早上','中午','还是|或者','打'],
'v5216':['工资|工钱|薪水','出去|走开','没在|没有在|不在','打工|工作','没资格|没有资格|无权'],
'v5768':['两餐|两顿|2顿|2餐','早饭|早餐','中饭|午饭|午餐','不吃晚|没吃晚|不吃夜|不吃饭'],
'v5973':['父母|爸妈','吵架|吵嘴|争吵','症状'],
'v5979':['外公|外祖父|姥爷','煤','一楼|1楼','抬|搬|扛','楼上'],
'v6204':['慈禧','咸丰','老公|丈夫','妻子|老婆|媳妇','压制|压着|压迫'],
'v2707':['前女友','不晓得|不知道|不清楚'],
'v5190':['资料','不晓得|不知道|不清楚'],
'v5931':['妈妈|母亲|我妈','做饭|烧饭','爸爸|父亲|我爸','下班','孩子|小孩','放学'],
'v3243':['三合','坦头','约架|约好打架'],
'v5395':['北方','饺子|水饺','南方','糍粑','糯米','好吃|美味'],
'v5758':['小糯米','杨幂','不太想|不想|不希望|不愿','女儿','抛头露面|露脸'],
'v1106':['明天|明日','抬|搬','村'],
'v2703':['速冻|冷冻','饺子|水饺','不太好|不好|不怎么好'],
'v4713':['晚上|夜里','学习','效率','不高|没那么高|很低'],
'v5275':['宾馆|酒店','打开|开了','水龙头','浪费'],
'v5090':['工作','别想|不要想|不要去想|别去想','游戏']}
CONF={'零钱':['挣钱','赚钱'],'挣钱':['零钱','零用钱'],'防止':['房子'],'房子':['防止'],'收集':['手机'],'手机':['收集'],'睡觉':['水饺'],'饺子':['睡觉'],'一幅':['衣服'],'衣服':['一幅'],'老师':['老实'],'老实':['老师']}
def short(x):return x['id'].replace('validation-','v').replace('long_train-','l')
def filter_gold(row):
    t=short(row)
    c=Counter(k for a,b,k in row['events'] if k not in DROP.get(t,'').split())
    if t in SENSE:
        k=SENSE[t];assert c[k]>0
        c[k+'借用']=c.pop(k)
    return c
def matches(s,k):
    expr='|'.join(map(re.escape,sorted(ALIASES[k.removesuffix('借用')],key=lambda w:-len(w))))
    return [(m.start(),m.end()) for m in re.finditer(expr,s)]
def fact(uid,s):return all(re.search(p,s) for p in CONTEXT[uid]) if uid in CONTEXT else None
def testrow(x,s):
    ref=norm(x['ref']);hyp=norm(s)
    gold=filter_gold(x);got=Counter();taken=set()
    # Longest match first. Do not re-use the same output span for multiple occurrences.
    for k in sorted(gold,key=lambda z:(-len(z),z)):
        for a,b in matches(hyp,k):
            if got[k]>=gold[k]:break
            if set(range(a,b)).isdisjoint(taken):
                got[k]+=1;taken.update(range(a,b))
    fp=set()
    for k,ws in ALIASES.items():
        if k in SPECIAL or any(w in ref for w in ws) or not matches(hyp,k):continue
        # A broader accepted synonym can itself be a valid translation. Count canonical sampled surfaces only.
        if any(w in hyp for w in SURFACE[k]):fp.add(k)
    conf={k for k in gold if any(w in hyp and w not in ref for w in CONF.get(k,[]))}
    return dict(hits=got,wrong_direction=sorted(conf),unmatched_targets=sorted(fp),context=fact(short(x),hyp),blank=not hyp,exact=hyp==ref)
def stats(a):
    n=a.sum(axis=0)
    good=n[0]>0
    if not np.any(good):return None
    return {'hits':int(n[1].sum()),'events':int(n[0].sum()),'types':int(good.sum()),'micro':float(n[1].sum()/n[0].sum()),'macro':float((n[1,good]/n[0,good]).mean())}
def compare(a,b):
    n=a.sum(axis=0);m=b.sum(axis=0);good=n[0]>0
    if not np.any(good):return {}
    rng=np.random.default_rng(20261215)
    d=b[:,1]-a[:,1]
    row=d.sum(axis=1);base=a[:,0].sum(axis=1)
    idx=rng.integers(len(row),size=(4000,len(row)));den=base[idx].sum(axis=1)
    micro=row[idx].sum(axis=1)[den>0]/den[den>0]
    perword=(m[1,good]-n[1,good])/n[0,good]
    macro=perword[rng.integers(len(perword),size=(4000,len(perword)))].mean(axis=1)
    return {'gain':int(d.clip(min=0).sum()),'loss':int((-d).clip(min=0).sum()),'delta_micro':float(row.sum()/base.sum()),'delta_macro':float(perword.mean()),
        'micro_row95':np.quantile(micro,[.025,.975]).tolist(),'macro_word95':np.quantile(macro,[.025,.975]).tolist()}
def evaluate(rows,preds,info):
    names=list(preds);base=names[0];report={};details=[]
    for x in rows:
        x['truth']=filter_gold(x);x['score']={k:testrow(x,p[x['id']]) for k,p in preds.items()}
        details.append(x)
    groups={'validation':lambda x:x['split']=='validation','long_all':lambda x:x['split']=='long_train',
        'long_new_script':lambda x:x['split']=='long_train' and not x['same_script'],
        'long_known_script':lambda x:x['split']=='long_train' and x['same_script'],
        'unrelated':lambda x:x['why']=='unrelated','context':lambda x:short(x) in CONTEXT,
        'confusion':lambda x:any(k in CONF for k in x['truth'])}
    near={x['id']:x for x in load(ROOT/'near.jsonl')}
    def strict(x):
        z=near[x['id']]
        return z['stratum']=='distinct' and not z['short'] and 1.1<=len(norm(x['ref']))/x['sec']<=7
    for x in rows:
        x['script_stratum']=near[x['id']]['stratum'];x['strict']=strict(x)
    for split in ['validation','long_train']:
        groups[split+'_strict']=lambda x,s=split:x['split']==s and x['strict']
        groups[split+'_near']=lambda x,s=split:x['split']==s and x['script_stratum']!='distinct'
        groups[split+'_sparse_or_short']=lambda x,s=split:x['split']==s and not x['strict'] and x['script_stratum']=='distinct'
    for src in sorted({x['src'] for x in rows}):groups['source_'+src]=lambda x,s=src:x['src']==s
    for g,keep in groups.items():
        rr=[x for x in rows if keep(x)]
        if not rr:continue
        result={'rows':len(rr),'systems':{},'paired':{}}
        for name in names:
            y=[x['score'][name] for x in rr]
            result['systems'][name]={k:sum(bool(q[k]) for q in y) for k in ['blank','exact','wrong_direction','unmatched_targets','context']}
            if name!=base:
                result['paired'][name]={}
                for key in ['exact','unmatched_targets','context','wrong_direction']:
                    old=[bool(x['score'][base][key]) for x in rr];new=[bool(q[key]) for q in y]
                    result['paired'][name][key]={'became_true':sum(not a and b for a,b in zip(old,new)),'became_false':sum(a and not b for a,b in zip(old,new))}
        words=sorted({k for x in rr for k in x['truth']})
        scopes={'tracked':words,'yubao':[k for k in words if k in info and info[k]['yubao']],
            'outside':[k for k in words if k in info and not info[k]['yubao'] and k not in SPECIAL],
            'out_of_train':[k for k in words if k in info and info[k]['train_rows']==0],
            'regional':[k for k in words if k in '天台 始丰 赤城 三合 坦头 晓得 蛮好 糍粑'.split()]}
        result['words']={}
        for scope,keys in scopes.items():
            if not keys:continue
            aa={name:np.array([[[x['truth'][k] for k in keys],[x['score'][name]['hits'][k] for k in keys]] for x in rr]) for name in names}
            result[scope]={name:stats(a) for name,a in aa.items()}
            if scope=='tracked':
                result['words']={k:{name:[int(a[:,1,i].sum()),int(a[:,0,i].sum())] for name,a in aa.items()} for i,k in enumerate(keys)}
            for name in names[1:]:result['paired'][name][scope]=compare(aa[base],aa[name])
        report[g]=result
    return report,details
def main():
    os.umask(0o077)
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=P);p.add_argument('--selftest',action='store_true')
    p.add_argument('files',nargs='*');a=p.parse_args()
    cohort=json.loads((ROOT/'cohort.json').read_text())
    for n,f in [('gold','gold.jsonl'),('inputs','inputs.jsonl'),('code','build.py'),('targets','targets.json')]:assert fsha(ROOT/f)==cohort[n]
    assert fsha(ROOT/'near.jsonl')=='d8f9ef1d7dd6eaf2c52e4d256aad70ca77b5594ba90fab80583bfdd4b7537117'
    g=load(ROOT/'gold.jsonl');info=json.loads((ROOT/'targets.json').read_text())
    assert len(g)==304 and len({short(x) for x in g})==304
    assert set(CONTEXT).issubset({short(x) for x in g})
    if a.selftest:
        pred={'copy':{x['id']:x['ref'] for x in g},'silence':{x['id']:'' for x in g}}
        r,d=evaluate(g,pred,info)
        assert r['context']['systems']['copy']['context']==len(CONTEXT),[x['id'] for x in g if x['score']['copy']['context']==False]
        for k in ['validation','long_all','validation_strict','long_train_strict']:
            assert r[k]['tracked']['copy']['micro']==1 and r[k]['tracked']['silence']['micro']==0
            print(k,r[k]['rows'],{s:r[k].get(s,{}).get('copy') for s in ['tracked','yubao','outside','regional','out_of_train']})
        print('SELFTEST_OK',fsha(P(__file__)));return
    assert a.out and len(a.files)>=2
    pred={};files={}
    for arg in a.files:
        name,path=arg.split('=',1);path=P(path)
        assert name not in pred and re.fullmatch('[a-zA-Z0-9._-]+',name)
        data=load(path)
        assert len(data)==len(g) and {x['id'] for x in data}=={x['id'] for x in g} and all(isinstance(x['text'],str) for x in data)
        pred[name]={x['id']:x['text'] for x in data};files[name]=fsha(path)
    res,d=evaluate(g,pred,info)
    a.out.mkdir(exist_ok=False,parents=True,mode=0o700)
    save(a.out/'review.jsonl',d)
    (a.out/'summary.json').write_text(json.dumps(dict(scorer=fsha(P(__file__)),cohort=fsha(ROOT/'cohort.json'),near=fsha(ROOT/'near.jsonl'),files=files,reports=res),ensure_ascii=False,indent=2))
    print('SCORED',a.out,fsha(a.out/'summary.json'))
if __name__=='__main__':main()
