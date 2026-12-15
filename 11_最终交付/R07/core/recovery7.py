"""Acceptance test in a private full copy, with no training package or dataset imports."""
from pathlib import Path
import sys,json,hashlib,torch,numpy as np
home=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(home))
import autoword,engine
def verify():
 base=Path(__file__).resolve().parent
 ref=base.parent/'R06/demos'
 assert autoword.BASE==home and not (home/'model').is_symlink()
 assert not any((home/'model').resolve()==d.resolve() for d in ((base/'auto/model'),))
 torch.set_num_threads(2)
 e=autoword.Engine();t=e.w.model.thinker
 assert all(str(home) in str(sys.modules[k].__file__) for k in ['engine','nets','lexicon7','parser7','qwen_asr','autoword'])
 calls=[];dec=[]
 h=t.audio_tower.register_forward_pre_hook(lambda m,a:calls.append(1));generate=e.w.model.generate
 def watch(*a,**kw):
  dec.append(1);return generate(*a,**kw)
 e.w.model.generate=watch
 x=engine.read_audio(ref/'Sister2.wav')
 entry=e.teach('姐姐',ref/'Sister.wav')
 check=[len(calls),len(dec)]
 assert check==[1,0]
 bank=json.loads((home/'factory7.json').read_text())
 db=next(v for v in bank if v['word']=='姐姐')
 assert db['digest']==entry['digest']
 trials={}
 def test(key,c,x):
  e.configure(c);calls.clear();dec.clear()
  a=e.transcribe(x);assert a['complete'] and len(calls)==len(dec)<=len(a['segments'])
  trials[key]=dict(n=len(e.router.words),calls=len(calls),decodes=len(dec),text=a['text'],hits=a['hits'],span=[(s['start'],s['end']) for s in a['segments']])
  print(key,len(e.router.words),len(calls),a['text'][:60])
 test('empty',dict(factory=False),x)
 test('removed',dict(disabled=['姐姐']),x)
 test('once',dict(factory=False,entries=[entry]),x)
 test('factory',{},x)
 test('override',dict(entries=[entry]),x)
 test('personal',dict(entries=[entry],disabled=['姐姐']),x)
 assert trials['factory']==trials['override']==trials['personal']
 assert trials['empty']['text']==trials['removed']['text']
 assert '姐姐' in trials['once']['text'] and '姐姐' in trials['factory']['text']
 # Test a nonfactory bank with identical speech under competing labels. No word-specific prompt.
 c2=e.teach('奶奶',ref/'Sister.wav');test('mismatch',dict(entries=[c2],disabled=['姐姐']),x)
 stack=np.concatenate([x,np.zeros(18000,dtype=np.float32),engine.read_audio(ref/'Neighbor.wav'),np.zeros(18000,dtype=np.float32),x,np.zeros(18000,dtype=np.float32),engine.read_audio(ref/'Hat2.wav'),np.zeros(18000,dtype=np.float32),x])
 test('joined',{},stack)
 assert trials['joined']['calls']>=2
 test('silent',{},np.zeros(32000,dtype=np.float32))
 assert not trials['silent']['hits']
 try:e.configure(dict(entries=[dict(entry,word='奶奶')]))
 except ValueError:pass
 else:raise AssertionError('mismatched personal signature was accepted')
 e.configure({})
 (base/'reload7.json').write_text(json.dumps(dict(portable=True,digest=db['digest'],teach=check,invalid_rejected=True,trials=trials),ensure_ascii=False,indent=1))
if __name__=='__main__':verify()
