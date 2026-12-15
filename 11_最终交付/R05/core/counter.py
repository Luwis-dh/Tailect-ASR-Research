"""Ablate known spouse glosses vs removing the same number of duration-matched controls.
Only direct matcher, Metric and Tower are retrained; calibration fixed, raw exemplars unchanged.
"""
import acoustic,metric,localize,warp,detector,combine,qbe,sys,re
from base import *
root=D;version=sys.argv[1]
assert version in ('noalias','placebo')
dst=D/version;dst.mkdir(exist_ok=True)
cache=CACHE/version;cache.mkdir(exist_ok=True)
a=items('train')
X,I,T=acoustic.training()
words=re.compile('老婆|媳妇|妻|爱人|太太|娘客|娘卡|老伴|对象|夫人|配偶|新娘|婆娘|女朋友|内人|太婆|老媪|黄脸婆')
hit=[j for j,t in enumerate(T) if words.search(t)]
used=set(hit);sham=[]
for j in hit:
 k=min((k for k in range(len(T)) if k not in used and a[I[k]][2]==a[I[j]][2]),key=lambda k:(abs(len(X[k])-len(X[j])),abs(len(T[k])-len(T[j])),abs(k-j)))
 used.add(k);sham.append(k)
ban=set(hit if version=='noalias' else sham)
keep=[i for i in range(len(I)) if i not in ban]
def trainset():return [X[i] for i in keep],[I[i] for i in keep],[T[i] for i in keep]
print('Excluded',len(ban),'known remaining',sum(words.search(T[i]) is not None for i in keep))
(dst/'exclude.ids').write_text(''.join(str(I[i])+'\n' for i in sorted(ban)))
def fetch(key):
 return torch.load(cache/(key+'.pt'),weights_only=True,mmap=True) if key.startswith('peaks') else qbe.data(key)
for mod in [acoustic,metric,localize,warp,detector]:
 mod.training=trainset;mod.D=dst;mod.data=fetch
warp.CACHE=cache
qbe.D=dst
torch.set_num_threads(2)
if not (dst/'ctc7.pt').exists():acoustic.ctc()
warp.prepare_fast()
if not (dst/'metric1_1400.pt').exists():metric.learn(1)
if not (dst/'local2200.pt').exists():localize.learn_local()
for key in ['mine','lock']:
 detector.evaluate(key);localize.test(key,[2200])
(dst/'alt').mkdir(exist_ok=True)
for k in ['mine','lock']:
 for p in (root/'alt').glob(k+'.port_avg_*.npy'):
  link=dst/'alt'/p.name
  if not link.exists():link.symlink_to(p)
(dst/'calibration.json').write_bytes((root/'calibration.json').read_bytes())
combine.D=dst
for k in ['mine','lock']:combine.infer(k)
print('[DONE]')
