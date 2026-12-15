"""Numerical detectors for acoustic/lexical support and for a specific edit.
Only portable split thresholds and leaves are loaded at inference, never a pickle.
"""
import json,hashlib
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parents[1]
def checksum(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def export(clf):
 data={'bias':float(clf._baseline_prediction[0,0]),'width':int(clf.n_features_in_),'trees':[]}
 for one in clf._predictors:
  assert len(one)==1
  nodes=one[0].nodes
  tree=[]
  for r in nodes:
   if r['is_leaf']:tree.append([float(r['value'])])
   else:
    assert not r['is_categorical']
    tree.append([int(r['feature_idx']),float(r['num_threshold']),int(r['left']),int(r['right'])])
  data['trees'].append(tree)
 return data
def score(data,vec):
 assert len(vec)==data['width']
 a=data['bias']
 for tree in data['trees']:
  u=tree[0]
  while len(u)>1:
   i,c,l,r=u
   u=tree[l if vec[i]<=c else r]
  a+=u[0]
 return a
def apply(data,x):
 assert x.ndim==2 and x.shape[1]==data['width'] and np.isfinite(x).all()
 return np.array([score(data,z.tolist()) for z in x],dtype='float64')
def openrule(name):
 d=json.loads((BASE/'models'/(name+'.json')).read_text())
 assert d['spec']['input']==checksum(BASE/'core/repair8.py')
 return d
def attach(rule,row):
 if not row['offers'] or 'll' not in row['offers'][0]:return
 from repair8 import make_features
 x=np.stack(make_features(row));a=apply(rule['edit'],x);b=apply(rule['term'],x)
 for i,z in enumerate(row['offers']):
  z['rule']=float(a[i]);z['term']=float(b[i])

