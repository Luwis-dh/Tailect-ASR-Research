"""Counts only. No model outputs, no authorized recordings opened."""
from natbase8 import *
def main():
    choices,options,grades,counted=eligible()
    g=panel();table=linked(g,options)
    available={};results={}
    for label,ok in [('zero',lambda n:n==0),('low',lambda n:1<=n<=5),('mid',lambda n:6<=n<=30),('common',lambda n:n>30)]:
        words={w for w in options if ok(counted[w])}
        parts=dict(all=words,lex={w for w in words if grades[w]},strong={w for w in words if grades[w]==2},
                   repeated={w for w in words if len(options[w])>1},
                   complete={w for w in words if any(choices[i]['ref']==w for i in options[w])},
                   edge={w for w in words if any(choices[i]['ref'].startswith(w) or choices[i]['ref'].endswith(w) for i in options[w])})
        available[label]={k:len(v) for k,v in parts.items()}
        results[label]={k:summarize(g,table,ws) for k,ws in parts.items()}
        print('[COUNT]',label,available[label],{k:{c:d for c,d in t.items() if c in ('all','strict','clear')} for k,t in results[label].items() if t},flush=True)
    body=dict(n=len(g),donor_rows=len(choices),donor_noncall_forms=len(options),donor_counts=available,joins=results,script=sha(__file__),base=sha(N/'natbase8.py'))
    public(N/'capacity8.json',body)
if __name__=='__main__':
    try:main()
    except Exception as e:fail(e)
