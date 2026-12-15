"""On-host exact-surface exclusion for simulated renaming only. A digest list is not anonymization."""
from group8 import *
from plan8 import oldwords
from aliases8 import raw_norm
def wide_hash():
    words={z['word'] for p in ('wideA','wideB') for z in rows(ROOT8/(p+'.source.jsonl'))}
    prefix={z['word'] for p in ('core.refs','cut.source','reserve.source') for z in rows(ROOT8/(p+'.jsonl'))}
    old=oldwords()
    assert len(words)==361 and len(prefix)==197 and len(old)==78 and len(words|prefix|old)==636
    assert all(1<=len(w)<=8 and w==raw_norm(w) for w in words|prefix|old)
    assert {h(w) for w in prefix}==set((ROOT8/'block197.sha256').read_text().split())
    payload=''.join(z+'\n' for z in sorted(h(w) for w in words)).encode('ascii')
    digest=commit('blockwide361.sha256',payload)
    print('[DONE]',len(words),digest,'lengths',Counter(len(w) for w in words),'old',Counter(len(w) for w in old))
if __name__=='__main__':wide_hash()
