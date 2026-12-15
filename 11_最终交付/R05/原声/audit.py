from draw import *
from extra import Q
import sys
sys.path.insert(0,str(D.parent/'panel'))
import create
def main():
 audio,meta,qq=create.vocab()
 rows=[z for z in load(D/'strata.jsonl') if z['mode']!='exclude']
 ids=sorted(map(int,(D.parent/'train.ids').read_text().split()))
 base={w for w in (D.parent/'panel'/'banned.txt').read_text().splitlines()}
 for i,z in enumerate(rows):
  j=200000+i;audio[j]=z['audio'];meta[j]=(j,z['src'])
 sp=create.speakers(audio,meta)
 aliases={sp[i] for i in ids if i in sp}
 inp=[]
 dup=[];warn=[]
 for i,z in enumerate(rows):
  j=200000+i
  seen=sp[j] in aliases if j in sp else None
  inp.append(dict(id=z['blind'],seen=seen,tag=sha(sp[j].encode())[:12] if j in sp else None,seen_old=z['seen_sp']))
  if seen!=z['seen_sp']:warn.append(z['blind'])
  for y in rows[:i]:
   a,b=z['ref'],y['ref']
   if any(a[m:m+5] in b for m in range(len(a)-4)):dup.append((z['blind'],y['blind']))
 info=[]
 texts=[meta[i][4] for i in ids]
 for w in '妻子 老婆 媳妇 女客 亲属卡 老娘 老姨 老爷 爷爷 奶奶 公公 婆婆 母亲 嫁人 娶妻子 零钱 细钞票 挣钱 赚钱 钞票 继母 父亲'.split():
  info.append(dict(word=w,banned=w in base,exact=sum(t==w for t in texts),contains=sum(w in t for t in texts)))
 print('Alias mismatch',warn,'dups',dup,'N',collections.Counter(z['seen'] for z in inp))
 print([(z['word'],z['contains']) for z in info])
 save(D/'minisplit.jsonl',inp)
 (D/'contacts.json').write_text(json.dumps(dict(similar=dup,train_words=info,alias_mismatch=warn),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
