from pathlib import Path
import json,sys
import numpy as np
C=Path('/dev/shm/r07')
def timed(p):return [json.loads(l) for l in open(C/(p+'.timed'))]
def formula(z):
 a,u,k,ct,r,g=[z[n] for n in ['audio','sync','z','ct2','p','gap']]
 base=a+3*(r-.4)+.15*(min(0,max(-9,z['ct']))+6)+.52
 b=u+4.5*(r-.40)+.095*(min(0,max(-9,ct))+6)+.78
 c=.85*u+.5*(k-a-.35)+5*(r-.40)+.09*(min(0,max(-9,ct))+6)+.82
 d=.65*u+.65*(k-a-.35)+6*(r-.36)+.06*(min(0,max(-8,ct))+6)+.75
 return [round(min(2.6,s)-g,2) for s in [base,b,c,d]]
def show(z):
 print('+' if z['truth'] and z['miss'] else ('=' if z['hit'] else '-'),z['id'],z['top'],z['w'],*[round(z[k],2) for k in ['gap','audio','sync','z','ct2','p','position','peak']],formula(z))
if __name__=='__main__':
 data=timed('dev')+timed('lock');diag=timed('diag')
 for k in range(4):
  u=[z for z in data if formula(z)[k]>.02]
  print('at',k,len(u),sum(z['truth'] and z['miss'] for z in u),sum(z['hit'] for z in u),sum(not z['truth'] and z['miss'] for z in u))
 for z in sorted(data,key=lambda z:-formula(z)[1]):
  if max(formula(z))>.02 and (z['miss'] or z['audio']-z['sync']>.4):show(z)
 print('diag')
 for z in diag:
  if z['w'] in ['姐姐','帽子'] and z['id'] in set('train-'+n for n in '72657 82548 102972 5341 119380 123775 72081 75937 65068 93902'.split()):show(z)
