"""R08 pre-unblinding, finite alias sensitivity audit. No test split, audio or hypotheses."""
from group8 import *
from rules8 import ALIASES8,OLD_PLUS
from score import SYN
from senses import ALIAS
import ast,unicodedata

def extract(filename,key):
    tree=ast.parse(Path(filename).read_text())
    items=[ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(k,ast.Name) and k.id==key for k in n.targets) and isinstance(n.value,ast.Dict)]
    assert len(items)==1,(key,len(items))
    return items[0]

def lookup():
    tables={
      'r04':{w:d['aliases'] for w,d in json.load(open('R04/natural/targets.json')).items()},
      'r05':{w:a.split('|') for w,a in ALIAS.items()},
      'r06':{w:a.split('|') for w,a in SYN.items()},
      'r07_parser':extract('R07/auto/parser7.py','keep'),
      'r07':OLD_PLUS,
      'r07_cold':extract('R07/panel/coldscore7.py','ALT'),
      'r07_rival':extract('R07/rival/audit.py','alias'),
      'r08':ALIASES8,
    }
    return tables

def raw_norm(s):
    return ''.join(c.lower() for c in unicodedata.normalize('NFKC',s.split('<asr_text>')[-1]) if c.isalnum())

def report():
    tables=lookup()
    prior=defaultdict(set); extra=defaultdict(set); keys=defaultdict(set); aliases=defaultdict(set);patterns=defaultdict(set)
    for group,table in tables.items():
        dst=extra if group=='r08' else prior
        for w,vals in table.items():
            assert isinstance(vals,(tuple,list))
            keys[group].add(w)
            literal={w}
            for v in vals:
                if v==w:continue
                if CJK.fullmatch(v):literal.add(v);aliases[group].add(v)
                else:patterns[group].add(v);dst[w].add(v)
            # Treat all forms of the same headword as possible alternatives, including reverse direction.
            for v in literal:dst[v].update(literal-{v})
    train=[z for z in rows(Path('R06/learn.jsonl')) if z['id'] not in (93063,98279,82597)]
    factory=[z for z in train if z['ref'] in SOLO]
    regular=[z for z in train if z['ref'] not in SOLO]
    aug=rows(ROOT8/'augment.jsonl')
    assert len(train)==15195 and len(factory)==64 and len(regular)==15131 and len(aug)==40670
    lines8a={'fit':regular+aug,'learn':train,'factory':factory,'augment':aug}
    text={}
    for k,seq in lines8a.items():
        text[k]='\n'.join(z['ref']+'\n'+raw_norm(z['text']) for z in seq)
    long_old=[z for z in rows(Path('R04/natural/gold.jsonl')) if z['id'].startswith('long_train-')]
    text['long_old']='\n'.join(raw_norm(z['ref']) for z in long_old)
    script='\n'.join(text[k] for k in ['learn','augment'])
    coverage={}
    for k,d in tables.items():
        coverage[k]=dict(heads=len(keys[k]),alternative_forms=len(aliases[k]),regex=len(patterns[k]))
    result=dict(tables=coverage,rows={k:len(r) for k,r in lines8a.items()},historical_long=len(long_old),panels={})
    for part,n in [('core',53),('cut',96),('reserve',48)]:
        data=json.load(open(ROOT8/(part+'.contacts.private.json')))
        assert len(data)==n
        info={}
        for w,z in data.items():
            p=set(prior[w]); a=set(extra[w])
            p_source={k for k in tables if k!='r08' and (w in keys[k] or w in aliases[k] or any(re.fullmatch(rx,w) for rx in patterns[k]))}
            def present(seq):return any(re.search(e,seq) for e in p)
            def addon(seq):return any(re.search(e,seq) for e in a)
            info[w]=dict(no_history=not z['exposed_to_previous_panels'] and not z['earlier_r08'],
                         history_long=w in text['long_old'],raw_train=w in script,
                         prior_name=bool(p_source),prior_link=bool(p),prior_alias_in_all=present(script),
                         prior_alias_in_fit=present(text['fit']),prior_alias_in_legacy=present(text['learn']),
                         extra_link=bool(a),extra_alias_in_all=addon(script),extra_alias_in_fit=addon(text['fit']),
                         extra_alias_in_legacy=addon(text['learn']),limited_alias_link=bool(a|p),
                         limited_alias_in_all=present(script) or addon(script),limited_alias_in_fit=present(text['fit']) or addon(text['fit']))
        for v in info.values():
            v['no_fixed_contact']=v['no_history'] and not (v['history_long'] or v['raw_train'] or v['limited_alias_in_all'])
            v['documented_without_found']=v['no_fixed_contact'] and v['limited_alias_link']
        def aggregate(data):return {'n':len(data),**{k:sum(v[k] for v in data) for k in next(iter(info.values()))}}
        result['panels'][part]=dict(all=aggregate(list(info.values())),first=aggregate([z for z in info.values() if z['no_history']]))
        json8(part+'.aliases.private.json',info)
        print('[FORMS]',part,result['panels'][part]['first'])
    print('[LIMITS]',result['rows'],result['historical_long'],result['tables'])
    json8('aliases8.json',result)
if __name__=='__main__':report()
