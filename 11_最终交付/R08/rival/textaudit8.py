"""Post-hoc n-gram and leakage probes. Does the two-alternative task require semantics?"""
from text8 import *
from math import log
from collections import defaultdict

def build(corpus):
    grams=[Counter(),Counter(),Counter()]
    for text in corpus:
        sent='^^'+text+'。'
        for j in range(2,len(sent)):
            for n in range(3):
                grams[n][sent[j-n:j+1]]+=1
    total=sum(grams[0].values())
    V=len(grams[0])+1
    # Add-0.1 on characters, back off via hierarchical Dirichlet posterior mean.
    def char(left,c):
        p=(grams[0][c]+.1)/(total+.1*V)
        for n in (1,2):
            s=left[-n:]
            # ^ is BOS only. Compute its state count below.
            k={'^':len(corpus),'^^':len(corpus)}.get(s,grams[n-1][s])
            p=(grams[n][s+c]+5*p)/(k+5)
        return log(p)
    def score(left,word,right):
        ctx='^^'+left
        res=[]
        for part in (word,right):
            r=0
            for c in part:
                r+=char(ctx,c)
                ctx+=c
            res.append(r)
        return np.asarray(res)
    return score

def audit():
    train=S.parent/'R06/learn.jsonl'
    data=[norm(t['ref']) for t in rows(train) if t['id'] not in {93063,98279,82597}]
    assert len(data)==15195
    score=build(data)
    gold={z['id']:z for part in PANELS for z in rows(S/f'panel/{part}.gold.jsonl')}
    llm=json.loads((HERE/'text8_V51.json').read_text('utf8'))['modes']['asr']
    prior=np.array(llm['prior'])
    raw=np.array(llm['raw'])
    def vote(delta,orig):
        if abs(delta)<1e-8:return orig
        return int(delta<0)
    features=[]
    def short(s):return s[:10]
    oil_phrases='油条 油炸 汽油 加油 油门 油盐 高油 过油肉 牛油果 奶油 很油'.split()
    ngram_seen=Counter()
    ids=Counter()
    for i,t in enumerate(trials()):
        g=gold[t['id']]
        s=norm(g['ref'])
        p=t['pair']
        truth=find(s,p)
        if truth is None:continue
        pair=PAIRS[p]
        a,b=pair
        w=pair[truth]
        q=t['orig']
        delta=score(t['left'],a,t['right'])-score(t['left'],b,t['right'])
        base=score('',a,'')[0]-score('',b,'')[0]
        clean=raw[i,0,:2]-raw[i,1,:2]
        llm_score=clean.sum()-prior[p,0]+prior[p,1]
        guess=vote(delta.sum()-base,q)
        z=dict(pair=p,group=g['group'],tag=t['panel'],id=t['id'],truth=truth,V51=q,
            trigram_pmi=guess,trigram_raw=vote(sum(delta),q),trigram_right=vote(delta[1],q),
            decoder_pmi=vote(llm_score,q),label=w,same_train=s in data)
        if w=='油':
            phrase=next((w for w in oil_phrases if w in s),'其他')
            ngram_seen[phrase]+=1
        ids[t['id']]+=1
        features.append(z)
    assert len(features)==414 and len(ids)==396
    def stats(v):
        methods={}
        for m in ('V51','trigram_pmi','trigram_raw','trigram_right','decoder_pmi'):
            methods[m]=dict(ok=sum(x[m]==x['truth'] for x in v),corrected=sum(x[m]==x['truth']!=x['V51'] for x in v),
                 damaged=sum(x[m]!=x['truth']==x['V51'] for x in v))
        return dict(n=len(v),unique_ids=len({x['id'] for x in v}),groups=len({x['group'] for x in v}),
                    panels=Counter(x['tag'] for x in v),same_train=sum(x['same_train'] for x in v),scores=methods)
    out=dict(script=sha(Path(__file__)),train_file=sha(train),training_rows=len(data),lm_script=sha(HERE/'text8.py'),
             eligible=stats(features),distinct_ids=len(ids),pairs_per_id=Counter(ids.values()),
             oil_lexical_environments=ngram_seen,
             train_occurrences={w:sum(z.count(w) for z in data) for pair in PAIRS for w in pair},
             by_label={w:stats([x for x in features if x['label']==w]) for pair in PAIRS for w in pair},
             by_pair={'/'.join(pair):stats([x for x in features if x['pair']==p]) for p,pair in enumerate(PAIRS)},
             focal={x['id']:{m:PAIRS[x['pair']][x[m]] for m in ('truth','V51','trigram_pmi','decoder_pmi')}
               for x in features if x['id'] in EXAMPLES and x['pair']<=1})
    print('[COUNTS]',out['eligible'],out['oil_lexical_environments'],out['train_occurrences'])
    for k,v in out['by_label'].items():
        print('[METRIC]',k,v['n'],v['groups'],[v['scores'][m]['ok'] for m in ('V51','trigram_pmi','decoder_pmi')])
    print('[FOCAL]',out['focal'])
    print('[DONE]',write('textaudit8.json',out))
if __name__=='__main__':audit()
