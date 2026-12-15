"""Pre-score counts and denominators only. All call-specific details stay on-host."""
from score8 import *
from group8 import json8
def catalog():
    out={}
    for part in SCOPE:
        seeds,gold=mappings(part);words=set(seeds)
        keys=contexts(part,seeds,gold);frame,subsets=corpus(part,gold,words)
        ix=Counter()
        for z in seeds.values():
            q='unverified' if not z['known'] else 'seen' if z['seen_learn'] else 'held'
            ix[q]+=1
        def exposure(ks):
            jj={j for j,w,g in ks}
            return dict(n=len(ks),words=len({w for j,w,g in ks}),rows=len(jj),
                        speaker_or_blocks=len({g for j,w,g in ks}),known_groups=len({g for j,w,g in ks if gold[j]['known']}),
                        known_episodes=sum(gold[j]['known'] for j,w,g in ks))
        def volume(ii):
            return dict(n=len(ii),seconds=round(sum(frame[j]['sec'] for j in ii),4),chars=sum(frame[j]['chars'] for j in ii),
                        positive_pairs=sum(len(gold[j]['positive']) for j in ii),factory_pairs=sum(len(gold[j]['factory']) for j in ii),
                        negative_target=sum(bool(gold[j]['target']) for j in ii))
        events={k:exposure(ks) for k,ks in keys.items() if part!='phone' or len({j for j,w,g in ks})>=5}
        areas={k:volume(ii) for k,ii in subsets.items() if part!='phone' or len(ii)>=5}
        out[part]=dict(terms=len(words),bank=len(words|SOLO),types=Counter(z['kind'] for z in seeds.values()),
                       lengths=Counter(str(len(w)) for w in seeds),support=ix,events=events,areas=areas)
        print('[DENOM]',part,areas['all'],{k:(events[k]['n'],events[k]['words']) for k in ('different_held','bank_unseen','all_banks_unseen','no_history','no_fixed_contact','different_held_no_fixed_contact') if k in events})
        if part=='phone':print('[LONG]',areas['long_qualified'],areas['long_qualified_unlinked'])
    print('[DONE]',json8('catalog8.json',out))
if __name__=='__main__':
    try:catalog()
    except Exception as e:
        print('[ERROR]',type(e).__name__,[v.lineno for v in traceback.extract_tb(e.__traceback__)])
        raise SystemExit(1)
