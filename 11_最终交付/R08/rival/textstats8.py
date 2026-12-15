"""Read no-audio evidence after both decoders have made all comparisons."""
from text8 import *
def evaluate():
    v=trials()
    gold={z['id']:norm(z['ref']) for part in PANELS for z in rows(S/f'panel/{part}.gold.jsonl')}
    hy7={z['id']:norm(z['text']) for part in PANELS for z in rows(S/f'{part}.R07.jsonl')}
    assert len(gold)==len(hy7)==3446
    stats={'files':{},'n':len(v),'sets':{},'examples':{},'comparisons':{}}
    ids=np.array([z['id'] for z in v]);pp=np.array([z['pair'] for z in v])
    orig=np.array([z['orig'] for z in v])
    truth=np.array([(q if q is not None else -1) for i,z in enumerate(v) for q in [find(gold[z['id']],z['pair'])]])
    cases=np.where(truth>=0)[0]
    def summarize(ix,opinion):
        q=truth[ix];r=opinion[ix]
        return dict(n=len(ix),correct=int((q==r).sum()),fix=int(((q==r)&(q!=orig[ix])).sum()),harm=int(((q!=r)&(q==orig[ix])).sum()),
                    by_class=[[int(((q==x)&(r==x)).sum()),int((q==x).sum())] for x in (0,1)])
    cohorts={f'{a}／{b}':[i for i in cases if pp[i]==p] for p,(a,b) in enumerate(PAIRS)}
    cohorts['all']=cases.tolist()
    for p,(a,b) in enumerate(PAIRS):
        key=a+'／'+b
        stats['sets'][key]=dict(hypothesis=int((pp==p).sum()),reference=sum(find(s,p) is not None for s in gold.values()),eligible=len(cohorts[key]))
    rankers={'V51':orig}
    for model in ('V51','Qwen'):
        fn=HERE/('text8_'+model+'.json')
        dat=json.loads(fn.read_text('utf8'))
        assert dat['lock']==sha(HERE/'text8.lock.json')
        stats['files'][fn.name]=sha(fn)
        for mode,scores in dat['modes'].items():
            prior=np.array(scores['prior'])
            y=np.array(scores['raw'])
            assert y.shape==(len(v),2,4)
            diff=y[:,0,:]-y[:,1,:]
            baseline=prior[pp,0]-prior[pp,1]
            word,right=diff[:,0],diff[:,1]
            method={'joint_pmi':word+right-baseline,'word_pmi':word-baseline,'word':word,'joint':word+right,
                    'right':right,'right1':diff[:,2],'right3':diff[:,3]}
            for key,a in method.items():
                tag='_'.join([model,mode,key])
                rankers[tag]=np.where(a>0,0,np.where(a<0,1,orig))
            for label in EXAMPLES:
                ix=[i for i in cases if ids[i]==label and int(pp[i])<=1]
                assert len(ix)==1
                i=ix[0]
                sym=PAIRS[int(pp[i])]
                rec=stats['examples'].setdefault(label,dict(reference=sym[int(truth[i])],V51=sym[int(orig[i])],
                     R07=sym[find(hy7[label],int(pp[i]))] if find(hy7[label],int(pp[i])) is not None else '无唯一词面'))
                rec[model+'_'+mode]=dict(choices=sym,tokens=[len(x) for x in dat['terms'][int(pp[i])]],
                     prior=round(float(baseline[i]),4),**{key:round(float(a[i]),4) for key,a in method.items()})
    for key,values in rankers.items():
        stats['comparisons'][key]={col:summarize(ix,values) for col,ix in cohorts.items()}
        if key in {'V51','V51_asr_joint_pmi','Qwen_asr_joint_pmi','Qwen_bare_joint_pmi','V51_asr_right'}:print('[METRIC]',key,stats['comparisons'][key])
    for k,z in stats['examples'].items():print('[DEMO]',k,z['V51'],z['reference'],z['V51_asr'],z['Qwen_asr']['joint_pmi'])
    print('[DONE]',write('textstats8.json',stats))
if __name__=='__main__':evaluate()
