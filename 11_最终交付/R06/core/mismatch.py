"""Same transcripts, same order, same background and optimizer. Move only the 64 acoustic references."""
from episode import *
from bench import evaluate
torch.set_num_threads(2)
e=old()
e.w.model.requires_grad_(False)
g,x=data()
words,examples,pool=make(e,g,x)
source=[x[i] for i in words]
for i,y in zip(words,source[1:]+source[:1]):x[i]=y
train2(e,words,examples,pool,g,x,'sham')
b=Dialect(e,D/'sham96.pt').install()
evaluate(e,'sham96','dev',b)
print('[DONE]')
