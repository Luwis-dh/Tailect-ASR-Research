"""Compare fresh complete candidates on fixed dev examples; recompute seen membership per candidate."""
from panel import *
def rekey(path,rows,out):
 by_id={x['id']:x['seen'] for x in rows}
 with out.open('w') as f:
  for x in map(json.loads,path.open()):
   x['seen']=by_id.pop(x['id'])
   print(json.dumps(x,ensure_ascii=False),file=f)
 assert not by_id
def report(dst,file,rows):
 for k in ('base','v51'):
  rekey(P('runs/R02_mid')/(k+'.jsonl'),rows,dst/(k+'.jsonl'))
 subprocess.run([sys.executable,'R02_metrics.py','--base',dst/'base.jsonl','--v51',dst/'v51.jsonl','--new',file,'--out',dst/'score'],check=True)
 d=read(dst/'score/summary.json')
 print('[METRICS]',dst,{k:v for k,v in d['models']['new']['overall']['rates'].items() if k in ('cer','del','ins','drop6','neg','correction','number','fact','uncertain')})
def evaluate(tag,step,extra=0):
 label=tag+str(step)+'c'+str(extra)
 dst=P('runs')/('R02_dev_'+label);dst.mkdir(exist_ok=True)
 rows=roster('validation','dev',step,extra)
 assert [x['id'] for x in rows]==read('runs/R02_mid/ids.json')
 out=dst/'new.jsonl'
 w=make(tag,step,extra)
 execute(w,rows,'batch',out);inspect_result(out,rows)
 if tag=='joint': 
  # Timing-only held-out playback. Avoid repeating transcripts from restricted material in logs.
  s=read_audio('R02_slow.wav')
  for i in range(3):
   a=time.monotonic();r=w.batch([s])[0];print('[HISTORY]',label,i,round(time.monotonic()-a,3),r['tokens'],r['status'])
 del w;torch.cuda.empty_cache()
 report(dst,out,rows)
def main():
 step=read(J/'best_proxy.json')['step']
 if sys.argv[1]=='J':
  for n in sorted(set((step,1800,read(J/'latest.json')['step']))):
   if ckpt(n).exists():evaluate('joint',n)
  evaluate('vguard',step)
 else:
  for n in [160,320,480]:
   if (C/'checkpoints'/('step-%08d'%n)).is_dir():evaluate('joint',step,n)
if __name__=='__main__':main()