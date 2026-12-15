"""Verify all training episodes before using accelerator time. Aggregate counts only."""
from calibset8 import prepare,subset,torch
from lesson8 import cues,rename
import pack8,trymem8,inspect
def main():
 torch.set_num_threads(2)
 assert inspect.getsource(cues).strip()==inspect.getsource(pack8.cues).strip()
 assert inspect.getsource(rename).strip()==inspect.getsource(trymem8.rename).strip()
 n=count=pos=0
 for r,ru,x,u,y,t in prepare():
  assert len(r)==len(ru) and len(x)==len(u)==len(y)==len(t)
  assert all(len(a)==len(b) for a,b in zip(x,u))
  assert r.shape[1:]==(16,384) and ru.shape[1:]==(16,640)
  n+=1;count+=len(x)*len(r);pos+=sum(map(len,y))
  if n in [1,7,200]:print('[CONTROL]',n,count,pos)
 print('[OK]',n,count,pos)
if __name__=='__main__':main()

