"""No transcripts or token sequences exported from the authorized instance."""
from drift8 import *
from statistics import median
STEPS=['SSSS','BSSS','SBSS','BBSS','BBBS','BBBB']
STACK=[('SSSS','BSSS'),('SSSS','SBSS'),('SSSS','BBSS'),('BSSS','BBSS'),('SBSS','BBSS'),('BBSS','BBBS'),('BBBS','BBBB'),('SSSS','BBBB')]
def read(name): return json.loads((HERE/name).read_text('utf8'))
def seqpair(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
def stats(g,k):
    z=[r[k] for r in g]
    diff=lambda x,a,b:x[a]['text']!=x[b]['text']
    old=[x for x in z if diff(x,'SSSS','BBBB')]
    out=dict(n=len(z),mode_changed=len(old),pairs={},among_change={},against_single={},against_batch={})
    for a,b in STACK:
        out['pairs'][a+'_'+b]=sum(diff(x,a,b) for x in z)
        out['among_change'][a+'_'+b]=sum(diff(x,a,b) for x in old)
    for m in STEPS:
        out['against_single'][m]=sum(diff(x,m,'SSSS') for x in z)
        out['against_batch'][m]=sum(diff(x,m,'BBBB') for x in z)
    out['mel_equal_switched']=sum(r['mel']['elements_bf16']==0 and diff(r[k],'SSSS','BBBB') for r in g)
    out['before_decoder']=sum(diff(x,'SSSS','BBBS') for x in old)
    out['after_decoder_only']=sum(not diff(x,'SSSS','BBBS') and diff(x,'BBBS','BBBB') for x in old)
    out['same_mode_replication']=sum(all(x[m]['reproduced'] for m in ('SSSS','BBBB')) for x in z)
    out['words_changed']={a+'_'+b:sum(x[a].get('changed')!=x[b].get('changed') for x in z) for a,b in STACK}
    out['diverge']=[]
    for row in g:
        x=row[k]
        if not diff(x,'SSSS','BBBB'): continue
        a,b=x['SSSS'],x['BBBB']
        idx=seqpair(a['tokens'],b['tokens'])
        out['diverge'].append(dict(id=row['id'],first_token=idx,mel_changed=bool(row['mel']['elements_bf16']),
             confidence_s=a['confidence'][idx] if idx<len(a['tokens']) else None,
             confidence_b=b['confidence'][idx] if idx<len(b['tokens']) else None,
             modes=['S' if x[t]['text']==a['text'] else 'B' if x[t]['text']==b['text'] else 'X' for t in STEPS]))
    return out
def summary(g):
    return dict(n=len(g),mel_different=sum(r['mel']['elements_bf16']>0 for r in g),
               mel_changed_more_than_last=sum(r['mel']['first_from_end']>1 for r in g),
               rel_last={t:round(median(r[t]['out']['rel'] for r in g),7) for t in ('combined','mel_only','pack_only')},
               no_token_count_change=all(r['mel']['tokens_s']==r['mel']['tokens_b'] for r in g),
               layer8_pack_changed=sum(r['pack_only']['L8']['neq']>0 for r in g),
               V51=stats(g,'V51'),R07=stats(g,'R07'))
def main():
    selected=select()
    a={'code':{n:h((HERE/n).read_bytes()) for n in ('drift8.py','factor8.py','driftstats8.py','frontend8.json','driftdemo8.json')},
       'steps':STEPS,'files':{}}
    g=[]
    for j,info in enumerate(selected):
        n=f'factor8_{j:02d}.json'
        item=read(n)
        assert info['id']==item['id'] and info['changed']==item['legacy_changed']
        assert a['code']['factor8.py']==item['source']
        a['files'][n]=h((HERE/n).read_bytes())
        g.append(item)
    for name,z in [('all',g),('changed',[r for r in g if r['legacy_changed']]),('stable',[r for r in g if not r['legacy_changed']])]:
        v=summary(z)
        print(name,v['n'],'mel',v['mel_different'],'L8',v['layer8_pack_changed'],'relative',v['rel_last'])
        for k in ['V51','R07']:print(k,v[k]['same_mode_replication'],v[k]['pairs'],v[k]['among_change'],v[k]['after_decoder_only'])
        a[name]=v
    print('[DONE]',write8('driftstats8.json',a))
if __name__=='__main__':main()
