"""Seal only approved data, source code, parameters and aggregates. No candidate outputs."""
from group8 import *
from score8 import seal8
import traceback
ALLOWED_PY='aliases8 audit8 augment8 block8 broad8 catalog8 clean8 cross8 group8 joint8 lex8 options8 pack8 panels8 phone8 phone_meta8 plan8 pool8 preflight8 qc8 rules8 score8 seeds8 seal8 survey8 test8 wave8 wave_detail8'.split()
SMALL='aliases8 audit8 augment catalog8 core cut general groups joint8 panels phone quarantine reserve wave8 wave.detail'.split()
def sources():
    fixed=[ROOT8/(s+'.py') for s in ALLOWED_PY]+[ROOT8/(s+'.json') for s in SMALL]
    fixed+=[ROOT8/x for x in 'protocol8.md lex8.bin broad8.bin augment.ids augment.jsonl learn_groups.json eligible.private.ids block197.sha256 playback.inputs.jsonl wave8.private.jsonl'.split()]
    for part in ['core','general','cut','reserve','phone']:
        fixed+=[ROOT8/(part+'.'+x) for x in ['inputs.jsonl','gold.jsonl']]
    for part in ['core','cut','reserve']:
        fixed+=[ROOT8/(part+'.'+x) for x in ['evidence.jsonl','contacts.private.json','aliases.private.json','refs.jsonl' if part=='core' else 'source.jsonl']]
    fixed+=[ROOT8/'before_signal_audit'/x for x in ('cut.inputs.jsonl','cut.gold.jsonl','cut.json','panels.json')]
    fixed += [Path(x) for x in '''R08/core/crop8.py R08/core/cut.refs.jsonl R08/core/cut.audit.jsonl
R07/auto/parser7.py R07/panel/pool7.py R07/panel/score7.py R07/panel/coldscore7.py R07/panel/acoustic7.py R07/rival/audit.py
R06/learn.jsonl R06/solo.json R06/panel/general.py R06/panel/score.py R06/panel/capacity.py R06/panel/make.py
R05/panel/create.py R05/panel/senses.py R05/panel/banned.txt R04/natural/targets.json R04/natural/gold.jsonl
runs/R03_F1/config.json runs/R03_F1/schedule.json runs/R03_partition/lock.ids'''.split()]
    clips=[Path(z['audio']).absolute().relative_to(Path.cwd()) for z in rows(Path('R08/core/cut.refs.jsonl'))]
    assert len(clips)==96 and all(p.parent==Path('R08/seeds') and re.fullmatch('[a-zA-Z0-9_-]+[.]wav',p.name) for p in clips)
    fixed+=clips
    assert len(fixed)==len(set(fixed))
    assert all(p.is_file() and not p.is_symlink() and re.fullmatch('[A-Za-z0-9/_.-]+',str(p)) for p in fixed)
    return sorted(fixed)
def write():
    assert sha(ROOT8/'core.refs.jsonl')=='1d30c53cbaf432916b3322b264a1e9b1d9d2ab2de837a11a6a59d36e5610404e'
    assert sha(ROOT8/'cut.inputs.jsonl')=='fbd1c181943f39021622557aebcb5a2b4d32ff70ddd0e9e8c8d9e2f59209a0c8'
    assert sha(ROOT8/'phone.inputs.jsonl')=='f296762f25ec10eca4497c7cf888d440ebecae7c4e3c69283ea4322ecd024fb9'
    assert sha(ROOT8/'augment.jsonl')=='0bd34b38b7a22a9724d43f3279a258cfa0ba6730aec6b96ec2032b04e174577a'
    assert sha(ROOT8/'catalog8.json')=='361655ae557119428832d2076111757798e4bb58c4c19d728755e30f0eae0f11'
    assert sha(ROOT8/'joint8.json')=='2ceb4ee0ebef7d7a41f9d87a93971112eb3c274feb64799a8f0c3410508623d0'
    files=sources()
    fp=commit('seal8.sha256',''.join(sha(p)+'  '+str(p)+'\n' for p in files).encode('ascii'))
    seal8(ROOT8/'seal8.sha256')
    print('[LOCKED]',len(files),fp,flush=True)
if __name__=='__main__':
    try:write()
    except Exception as e:
        print('[ERROR]',type(e).__name__,[v.lineno for v in traceback.extract_tb(e.__traceback__)])
        raise SystemExit(1)
