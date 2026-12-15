"""R05 private one-shot search. The comparison transcripts are always left intact."""
from base import *
from safe import Safe,run
from runtime5 import Finder
import fcntl
S=0.1362571716308594
B=1.4945154190063479
def annotate(finder,x,result,ref,passage=None):
 windows=[]
 for i,z in enumerate(result['segments']):
  if z['status']=='silent':continue
  a,b=[round(z[k]*16000) for k in ('start','end')]
  # Preserve sentence context but search overlapping subwindows for multiple occurrences.
  L=12*16000
  starts=list(range(a,max(a,b-L),10*16000))
  last=max(a,b-L)
  if len(starts)>1 and last-starts[-1]<16000:starts.pop()
  for u in starts+[last]:windows.append((i,u,min(b,u+L)))
 candidates=[]
 for j in range(0,len(windows),12):
  group=windows[j:j+12]
  waves=[np.pad(x[u:v],(0,max(0,4800-(v-u)))) for i,u,v in group]
  out=finder.search(waves)
  if passage is not None:
   s,at=passage.search(waves)
   out['words']=out['words']+[ref['meaning']]
   out['speech']=np.column_stack([out['speech'],s])
   out['speech_loc']=np.concatenate([out['speech_loc'],at[:,None]],axis=1)
  for k,(i,u,v) in enumerate(group):
   z=result['segments'][i]
   for h,w in enumerate(out['words']):
    custom=bool(ref) and h==len(out['words'])-1
    val=float(out['speech' if custom else 'both'][k,h])
    manual=val<((3.670998096466065 if passage is not None else S) if custom else B)
    if manual and not custom:continue
    loc=out['speech_loc' if custom else 'label_loc'][k,h]
    if loc[0]<0:loc=out['speech_loc'][k,h]
    a=max(u/16000,u/16000+float(loc[0])/13-.72)
    b=min(v/16000,u/16000+(float(loc[1])+1)/13+.72)
    if a>=b:continue
    if custom:
     reason=('未过门槛，仅供手动查询。' if manual else '高分声音线索，仍可能误报。')+'意思由你提供，近音、异义和同一录音复用需核听。'
    else:
     reason=('与旧稿文字相符。' if w in z['old_hyp'] else '旧稿没出现这个写法。')+'模型也参考了普通话字形，未确认实际读法和词义。'
    note=dict(word=(ref.get('form') or ref['meaning']) if custom else w,meaning=ref['meaning'] if custom else w+'（语保题面）',
     source='自选词 · 声音检索' if custom else 'R05 · 声音与文字检索',reason=reason,start=round(a,3),end=round(b,3),
     manual_only=manual,score=round(val,4))
    if custom:
     note.update(reference_id='user')
     if passage is not None:note['source']='自选词 · 原句定位检索'
    candidates.append((val,i,note))
 kept=[];less=0
 for _,i,n in sorted(candidates,key=lambda p:-p[0]):
  if any(q['source']==n['source'] and q['word']==n['word'] and abs(q['start']-n['start'])<1.1 for q in kept):continue
  if n['manual_only']:
   if less>=3:continue
   less+=1
  result['segments'][i]['notes'].append(n)
  kept.append(n)
 return result
def main():
 start=time.time()
 x=read(sys.argv[1])
 if not 0<len(x)<=1800*16000:raise ValueError('录音长度异常')
 torch.set_num_threads(1)
 r=Safe();loaded=time.time()
 result=run(r,x);done=time.time()
 f=Finder();ref=None;passage=None
 if len(sys.argv)>3:
  wave=read(sys.argv[3]);ref=json.load(open(sys.argv[4]))
  if 'span' in ref:
   from passage import Passage
   passage=Passage(f,wave,*ref['span'])
  else:f.register(wave,ref['meaning'])
 registered=time.time()
 annotate(f,x,result,ref,passage)
 if ref:
  from secondlook import addcheck
  addcheck(f,x,result,wave,ref)
 result.update(version='R05',search_revision='pad182-r3',elapsed=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()//2**20,
  stages=dict(load=loaded-start,asr=done-loaded,bank=registered-done,search=time.time()-registered))
 Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf8')
if __name__=='__main__':
 with open(D/'gpu.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  main()
