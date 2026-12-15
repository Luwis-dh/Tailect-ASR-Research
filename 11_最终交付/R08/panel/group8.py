"""Group magic records, treating shared participant identifier OR alias as a potential match."""
from pool8 import *
import numpy as np
def gid(g,i):
    return h('R08people'+g[i])[:20]
def commit(name,data):
    out=ROOT8/name
    if out.exists():assert out.read_bytes()==data,name
    else:
        with out.open('xb') as f:f.write(data)
    return sha(out)
def json8(name,obj):
    return commit(name,(json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=1)+'\n').encode('utf8'))
def lines8(name,seq):
    return commit(name,''.join(json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=False)+'\n' for obj in seq).encode('utf8'))
def groups8(x):
    m,g,sp,audio,learn,voice,strict=map(x.get,('m','g','sp','audio','learn','voice','strict'))
    assign={str(i):gid(g,i) if i in sp else None for i in learn}
    assert len(assign)==15195
    def summarize(ii):
        raw=[];gids=[];ids=defaultdict(set);names=defaultdict(set)
        for i in ii:
            if i not in sp:continue
            rawid,_,alias=Path(audio[i]).parent.name.partition('-')
            raw.append(rawid);gids.append(g[i]);ids[g[i]].add(rawid)
            if alias:names[g[i]].add(alias)
        return dict(n=len(raw),ids=len(set(raw)),components=len(set(gids)),largest=max(Counter(gids).values()),largest_ids=max(map(len,ids.values())),largest_names=max(map(len,names.values())),row_quartiles=np.quantile(list(Counter(gids).values()),[.25,.50,.75]).tolist())
    info=dict(all=summarize(m),train=summarize(learn),held=summarize([i for i in strict if g[i] not in voice]),sha256=json8('learn_groups.json',assign),unknown=sum(i not in sp for i in learn))
    print('[GROUPS]',info)
    json8('groups.json',info)
if __name__=='__main__':groups8(prep(True))
