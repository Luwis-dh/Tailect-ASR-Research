"""Replay the exact training sampler choices without touching weights or evaluation data."""
from ctrain8 import *
from tapes8 import getfit
from collections import defaultdict
from itertools import chain
def main():
    torch.set_num_threads(2)
    _,g,_=getfit('hearB');assert len(g)==55801
    h=load(out('hearB'),mmap=True)
    pos=anchors('hearB')['pos']
    p=load(HERE/'confusers.pt')
    train=json.loads((HERE/'design8.json').read_text())
    assert digest(HERE/'ctrain8.py')==train['files']['ctrain8.py']
    c=Contrast.__new__(Contrast);c.text=[r['ref'] for r in g]
    c.real={};c.crop={};c.peers=defaultdict(list);words=[]
    index=[]
    for w,opts in h['tasks'].items():
        for i,j,choices in opts:
            usable=[];start=len(index)
            for k,t in choices:
                if pos[k][t+len(w)-1]-pos[k][t]>21:continue
                assert c.text[i]!=c.text[k] and g[k]['group']!=g[i]['group'] and g[k]['sha']!=g[i]['sha']
                assert g[k]['ref'][t:t+len(w)]==w
                index.append((i,j,k));usable.append(k)
            if usable:(c.real if j<0 else c.crop).setdefault(w,[]).append((start,usable))
        if w in c.real or w in c.crop:
            words.append(w)
            for char in set(w[0]+w[-1]):c.peers[char].append(w)
    c.one=[w for w in c.real if len(w)==1]
    c.full=[w for w in c.real if len(w)>1]
    c.duo=[w for w in c.full if len(w)==2]
    c.long=[w for w in c.full if len(w)>2]
    c.clips=sorted(c.crop)
    words.sort(key=lambda w:(len(w),w))
    assert hashlib.sha256(('\n'.join(words)+'\n').encode()).hexdigest()==p['spec']['keys_sha']
    c.closest={w:[words[j] for j in row if j>=0] for w,row in zip(words,p['near'].tolist(),strict=True)}
    totals=Counter()
    unique=defaultdict(set)
    for j in range(train['step']):
        s=train['seed']*1131357+j
        idx,skip,selected=c.sample(s,train['batch'])
        labels={v:k for k,v in enumerate(selected)}
        assert len(labels)==train['batch'] and not np.any(np.diag(skip))
        totals['excluded_cross_positives']+=int(skip.sum())
        for row,(w,k) in enumerate(zip(selected,idx)):
            i,ref,target=index[k];kind='full' if ref<0 else 'crop'
            unique['words'].add(w);unique['teacher_voices_known'].add(g[i]['group'])
            unique['support_ids'].add(ref);unique['query_rows'].add(target)
            unique[kind+'_words'].add(w);unique['directed_pair'].add((ref,target))
            totals[kind]+=1;totals[kind+'_length_'+str(len(w))]+=1
            totals[kind+'_'+('known' if g[i]['group'] is not None else 'unknown')]+=1
            assert g[target]['group'] is not None and w in c.text[target]
            near=[v for v in c.closest[w] if v in labels and not skip[row,labels[v]]]
            totals['with_near']+=int(bool(near))
            totals['with_near_no_shared_letter']+=int(any(set(w).isdisjoint(v) for v in near))
            totals['near_count']+=len(near)
            if len(w)==2:
                totals['two']+=1
                totals['two_with_near']+=int(bool(near))
    unique['teacher_voices_known'].discard(None)
    assert totals['full']+totals['crop']==train['step']*train['batch']
    report=dict(code=digest(Path(__file__)),plan=digest(HERE/'design8.json'),totals=dict(totals),
                unique={k:len(v) for k,v in unique.items()})
    path=HERE/'sampling.json'
    text=json.dumps(report,ensure_ascii=False,sort_keys=True,indent=1)+'\n'
    if path.exists():assert path.read_text()==text
    else:
        with path.open('x') as f:f.write(text)
    note('[SAMPLING]',report,digest(path))
if __name__=='__main__':main()
