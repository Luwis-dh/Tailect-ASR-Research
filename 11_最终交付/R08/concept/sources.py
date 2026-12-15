"""Whole-recording joins by aggregate checksum only. Run on the approved host."""
from panel import M,HERE,authorize,lines,textsha
FULL='C14 C21 F04 F08 F10 H07 H11 H13 H20 M068.q01 N04 N08 U273 X01 Y01'.split()
EXTRA='W01 W02 W03 W04 W05'.split()
def fingerprint(table):
    return textsha(''.join(k+table[k] for k in sorted(table)))
if __name__=='__main__':
    authorize(False)
    d={q['tag']:r['pcm'] for r in lines(M/'meaning.gold.jsonl') for q in r['checks']}
    for x in [FULL,EXTRA]:
        print('[SOURCE]',len(x),fingerprint({t:d[t] for t in x}))
