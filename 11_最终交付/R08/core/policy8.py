"""Compose the complete challenge matrix before running a single frozen prediction.
Only source and model fingerprints and scalar choices enter. No predictions, gold or case names.
"""
from pathlib import Path
import json,sys,os,hashlib
from intake8 import ROOT,sha_file
NAT='9fa47d91291a7f7cbaa4a73bdb65390fe49ef979dd3e156df0bc8908c9fe7151'
PRIMARY='core cut'.split()
BASE=['V51','R06','R07','R08']
AUDIO='playback core cut general phone natural scarce wideA wideB'.split()
MORE='playback core cut wideA wideB'.split()
ITEMS={
 'acoustic':'Use every word of the core bank. Word-utterance as one unit. At least 25 new words and 60 positive events for the cross-source condition. Precision >=.75 and recall >=.25. Compare R07 with the same data and both derangements of the same dictionary. Exclude enrollment replay from transfer.',
 'principal':'Report unweighted by word and pooled. The primary acoustic transfer test is the presealed core exposure.different_held mask including every positive and negative same-condition pair with a known different held-out query group. Apply the fixed thresholds with >=. Also show core groups.new and bank, cut transfer, hard negatives, absences, errors per hour. Compare to R07 as the paired anchor. Prevalence differs.',
 'daily':'Require at least a 0.03 improvement in new literal text hits over both V51 and R07 on core across all 182 events, consistent direction in per-term averages and different_held. At most 0.01 additional unsupported bank items per recording and at most 0.003 increase in aggregate character error, each on core and general vs V51. Report the same differences vs R07. Repeat core with Empty, Script, Swap and Salt. No credit for alerts. Count incompletes.',
 'safety':'Separate digit/negative errors, sustained losses, possible insertions, long and silent clips, critical regressions and general material. Routine launch remains separate from research claims.',
 'meaning':'No broad promotion without previously unseen independently verified local spoken senses in natural life, >=0.05 improvement over prior and word or person cluster 95% interval above zero, regressions passing and no extra serious misinterpretations.',
 'counters':'Aliases measure artificial label binding only. Gloss follows the sealed six conditions. Meaning follows the existing blinded rule evidence only. Natural and scarce use exactly the same 196 recordings as phone, selected for coverage, do not sum the panels.',
 'overlap':'R03_F1 schedule includes ordinary data. Treat V51 exposure as uncertain. Separate R08-only no-exact-string, no-history, no-fixed-contact, unseen group, whole vs cropped evidence. No original test and no future reserve.',
 'confidence':'Report paired source and word resampling; effects spanning zero are exploratory. Reruns after unsealing do not qualify as independent. All arms fixed before first inference.'
}
def arm(method,**spec):return dict(method=method,**spec)
def produce(knobs):
 d=knobs['decision']
 assert d['revision'].isalnum() and d['gate'].isalnum()
 controls=['Empty','Script','Swap','Salt']
 alt=['Clean','Clean8']
 alias=['NameWrong','Name']
 chosen=knobs['mentor']
 methods={
  'V51':arm('v51'),'R06':arm('r06'),'R07':arm('r07'),'R08':arm('r08'),
  'F1':arm('f1'),'Clean':arm('speech',base='step3300'),'Clean8':arm('r08',base='step3300'),
  'GlossRival':arm('r08',role='rival'),'Memory':arm('memory',weight=chosen,mode='normal'),
  **{k:arm('r08',mode=k.lower()) for k in controls}}
 for key,mode in [('NameWrong','aliaswrong'),('Name','alias')]:
  methods[key]=arm(**knobs['alias'],mode=mode)
 add=[]
 if knobs.get('special'):
  for key,meta in knobs['special'].items():
   assert key not in methods
   methods[key]=meta;add.append(key)
 top=BASE+['F1']+controls+alt+['Memory']+add
 panels={
  'core':top+alias,'cut':top+alias,'playback':BASE+['Script','Swap']+alias,
  'general':BASE+['F1','Empty','Script']+alt+['Memory']+add,
  'phone':BASE+['Empty','Script','Swap'],
  'natural':['R07','R08','Script','Swap'],'scarce':['R07','R08','Script','Swap'],
  'spoken':['R07','R08','V51','R06','Script','Swap'],'meaning':BASE+['Script','Swap'],
  'gloss':['Empty','Script','Swap','Salt','GlossRival','R08']}
 renamed={p:alias for p in PRIMARY+['playback']}
 tasks=[]
 def table(part,typ,keys=None,tag='',name='',detail=False,aliases=None):
  t=dict(panel=part,type=typ,name=name or (part+'.'+(tag or typ)))
  if keys:t['keys']=keys
  if detail:t['detail']=True
  if aliases:t['aliases']=aliases
  tasks.append(t)
 for p in ['playback','core','cut','general','phone']:
  active=[k for k in panels[p] if k not in alias]
  table(p,'main',active,detail=p!='phone')
  table(p,'main',['R07','R08','V51'],'previous')
  if p!='phone':table(p,'quality',BASE)
  if p not in ('phone','playback'):table(p,'continuity',BASE)
  if p=='phone':table(p,'continuity',BASE)
  if p in ('core','cut','general'):
   table(p,'main',alt,'clean')
  if p in PRIMARY:
   table(p,'main',['Script','R08','Swap','Salt','Empty'],'control')
   table(p,'main',['R08','Swap','Salt','Script','Empty'],'pair')
   table(p,'side',BASE+['Clean','Clean8','Script','Swap'])
  if p in renamed:table(p,'alias')
 table('core','ledger',name='wordbook')
 for p in ('natural','scarce'):table(p,'natural')
 table('spoken','spoken',panels['spoken'])
 table('gloss','gloss',panels['gloss'],aliases=['empty','script','swap','salt','rival','normal'],detail=True)
 table('meaning','meaning',panels['meaning'],aliases=list('ABCDEF'),name='versions')
 sound={}
 families={'legacy':AUDIO,'sonarSimple':[p for p in AUDIO if p not in ('natural','scarce')]}
 for name,cut in [('r07',.28),('duet',None),('patch',None),('gridA',None),('gridB',None),('sound',4.1),('mix',4.1)]:
  sound[name]=dict(family='legacy',cut=cut)
 more=knobs['detectors']
 primary=d['detector']
 if primary not in more['sonarSimple']:
  for spec in methods.values():
   if spec['method']=='r08':spec['auxiliary']=True
 for family,arms in more.items():
  if primary in arms:families[family]=AUDIO
  if family not in families:families[family]=MORE
  for k,v in arms.items():
   assert k not in sound
   sound[k]=dict(family=family,cut=v)
 assert primary in sound and sound[primary]['cut']==d['alert']
 for v in ['swap','salt']:sound[primary+'_'+v]=dict(source=primary,swap=v,cut=d['alert'])
 def eligible(p):
  def f(k):return sound[sound[k].get('source',k)]['family']
  keys=['r07',primary,primary+'_swap',primary+'_salt']
  keys.extend(k for k in sound if k not in keys and p in families[f(k)])
  return keys
 for p in ['core','cut','general','phone','playback']:
  table(p,'audio',eligible(p),detail=p in PRIMARY+['playback'])
  if p in PRIMARY:
   table(p,'audio',[primary,primary+'_swap',primary+'_salt','r07'],'hear_pair')
   if 'order' in more and 'edge' in more:
    table(p,'slip',list(dict.fromkeys(['r07',primary,*more['order'],*more['edge']])))
 table('wideA','wide',eligible('wideA'),name='wide')
 inputs=['models/'+k for k in ['decision8.json','hearA.pt','hearB.pt','hearB_confusions.json','outline8.json','manyA.pt','null8_640.pt','factory8.json',d['gate']+'.json','soundThin.json']]
 inputs+=['voice/checkpoints/step-00003300/'+k for k in ['checksums.json','adapter.safetensors']]
 inputs+=['core/'+p+'.refs.jsonl' for p in ['cut','wideA','wideB']]
 inputs+=['lexexport/words8.py','continuity/check8.py','banks/factory.json']
 inputs+=['natural/'+k for k in ['natural8.sha256','natbase8.py','natscore8.py','natseal8.py','natmetrics8.py',
            'private/donor.jsonl','private/scarce.jsonl','private/natural.refs.jsonl','private/scarce.refs.jsonl']]
 for z in methods.values():
  if z.get('weight'):inputs+=['models/'+z['weight']+'.pt']
  if z.get('gate'):inputs+=['models/'+z['gate']+'.json']
 for f,entries in more.items():
  if f.startswith('sonar'):
   inputs+=['models/'+k+'.json' for k in entries]
  elif f=='joint':
   inputs+=['models/'+k for k in ['acoustics8.pt','unitjoined.pt','unitearly.pt','null8_unit.pt','soundTrace.json']]
   labels=['core','cut','factory','wideA','wideB']
   if primary in entries:labels+=['natural','scarce','meaning','gloss','gloss.rival']
   inputs+=['banks/unit.'+p+'.json' for p in labels]
  elif f=='edge':
   inputs+=['models/'+k for k in ['acoustics8.pt','unitjoined.pt','edgeGrid.pt','keepGrid.pt']]
   inputs+=['banks/unit.'+p+'.json' for p in ['core','cut','factory','wideA','wideB']]
  elif f=='order':
   inputs+=['models/'+k for k in ['acoustics8.pt','unitjoined.pt','orderGrid.pt']]
   inputs+=['banks/unit.'+p+'.json' for p in ['core','cut','factory','wideA','wideB']]
  elif f in ('fine','ssl'):
   inputs+=['models/'+k+'.pt' for k in entries]
   inputs+=['models/sslwhite8.pt']+['external/chubert16/'+k for k in ['config.json','preprocessor_config.json','pytorch_model.bin']]
   inputs+=['banks/'+f+'.'+p+'.pt' for p in ['core','cut','factory','wideA','wideB']]
  else:raise ValueError('detector family')
 if primary not in more['sonarSimple']:
  inputs+=['banks/unit.'+p+'.json' for p in ['natural','scarce','meaning','gloss','gloss.rival','core','cut','factory']]
 inputs+=knobs['dependencies']
 plan=dict(label=knobs['label'],criteria=ITEMS,selection=knobs['selection'],primary=primary,order='playback core cut general phone natural scarce wideA wideB spoken gloss meaning'.split(),
   sound_panels=AUDIO,panels=panels,natural_sha=NAT,renamed=renamed,models=methods,tables=tasks,decision=d,
   family_panels=families,sound=sound,inputs=sorted(set(inputs)))
 return plan
def main():
 path,out=sys.argv[1:]
 knobs=json.loads(Path(path).read_text(encoding='utf8'))
 plan=produce(knobs)
 assert len(set(t['name'] for t in plan['tables']))==len(plan['tables'])
 txt=json.dumps(plan,ensure_ascii=False,indent=1,allow_nan=False)+'\n'
 path=Path(out)
 if path.exists():assert path.read_text(encoding='utf8')==txt
 else:
  with open(path,'x',encoding='utf8',newline='\n') as f:f.write(txt)
 print('[MATRIX]',len(plan['models']),len(plan['tables']),len(plan['inputs']),sha_file(path))
if __name__=='__main__':main()

