from accept import *
from engine import bounds
def flat(x):
 # Exclude only near-stationary, high-flatness broadband noise.
 if len(x)<16000:return False
 frames=x[:len(x)//400*400].reshape(-1,400)
 energy=np.mean(frames**2,axis=1)
 if energy.min()<1.e-9 or energy.max()>1.9*energy.min():return False
 bins=np.abs(np.fft.rfft(frames,axis=1))[:,1:]
 return np.median(np.exp(np.log(bins+1.e-9).mean(axis=1))/bins.mean(axis=1))>.81
def main():
 out=P('runs/R02_context');out.mkdir(exist_ok=True)
 step=3600;extra=480
 m=make('release',step,extra)
 m.cfg['pauses']=False
 rows=roster('validation','dev',step,extra)
 f=out/'context.jsonl'
 execute(m,rows,'batch',f);inspect_result(f,rows)
 p=P('runs/R02_dev_joint3600c480')
 subprocess.run([sys.executable,'R02_metrics.py','--base',p/'base.jsonl','--v51',p/'v51.jsonl','--new',f,'--out',out/'score'],check=True)
 d=read(out/'score/summary.json')
 print('[QUALITY]',d['models']['new']['overall']['rates'])
 designs=read('runs/R02_pressure/design_private.json')
 import rapidfuzz.fuzz
 results=[]
 for x in designs:
  if x['group']!='mix' and x['id'] not in ['validation-637','long_validation-1']:continue
  r=m.transcribe(x['a']);h=r['text']
  rec={'id':x['id'],'n':len(r['segments']),'hyp':h,'status':r['complete']}
  if x['group']=='mix':rec['anchors']=[round(rapidfuzz.fuzz.partial_ratio(metrics.norm(t),metrics.norm(h))/100,4) for t in x['phrases']]
  results.append(rec)
 write(out/'details_private.json',results)
 print('[QUAL]',np.mean([v['anchors'] for v in results if 'anchors' in v],axis=0))
 print('[FLAT]',flat(read_audio('runs/R02_pressure/white.wav')),sum(flat(read_audio(x['a'])) for x in data('validation')))
 print('[DONE]')
if __name__=='__main__':main()