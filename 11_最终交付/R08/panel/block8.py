"""On-host exclusion filter for retrospective development only. Digest lists are not anonymisation."""
from group8 import *
def main():
    forms={z['word'] for p in ('core.refs','cut.source','reserve.source') for z in rows(ROOT8/(p+'.jsonl'))}
    assert len(forms)==197 and all(2<=len(w)<=5 for w in forms)
    payload=''.join(v+'\n' for v in sorted(h(w) for w in forms)).encode()
    print('[DONE] exclusion only',len(forms),commit('block197.sha256',payload))
if __name__=='__main__':main()
