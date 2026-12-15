"""Post-hoc correction of 'directory' as speaker proxy. No final material."""
from joint8 import *
def run():
    g=inputs('learn')
    ids,seen=pairset()
    first=json.loads((HERE/'fit8.json').read_text())
    assert first['pairing']==seen
    lut=json.loads((R/'R08/panel/learn_groups.json').read_text())
    def group(j):return lut.get(str(g[j]['id']))
    dirs=set();known=set();members=set()
    q=Counter()
    for i,_,k,_ in ids:
        i,k=int(i),int(k)
        a,b=group(i),group(k)
        if a is None or b is None:q['unknown']+=1
        elif a==b:q['same']+=1
        else:q['different']+=1
        for j in (i,k):
            f=Path(g[j]['audio']).parent
            dirs.add(f)
            if group(j):
                known.add(group(j));members.add((f,group(j)))
    data=dict(source=sha(HERE/'fit8.json'),mapping=sha(R/'R08/panel/learn_groups.json'),
              script=sha(Path(__file__)),directories=len(dirs),known_groups=len(known),associations=len(members),
              total_pairs=len(ids),conditions=q)
    print('[SPEAKER]',data)
    print('[DONE]',write('speaker8.json',data))
if __name__=='__main__':run()
