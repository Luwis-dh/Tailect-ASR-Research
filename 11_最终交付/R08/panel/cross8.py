"""Mark distinct training, evaluation, and already-present textual exposure separately."""
from group8 import *
def run():
    subjects={k:{z['word'] for z in rows(ROOT8/(k+'.evidence.jsonl'))} for k in ['core','cut','reserve']}
    data={k:rows(ROOT8/(k+'.gold.jsonl')) for k in ['core','cut','reserve','general','phone']}
    for target in ['cut','reserve']:
        touched=set()
        for panel in ['core','general','phone','cut','reserve']:
            if panel==target:continue
            d=data[panel];observed=[z for z in d if any(w in z['ref'] for w in subjects[target])]
            touched|={w for z in observed for w in subjects[target] if w in z['ref']}
            scores=Counter(w for z in d for w in z['positive'])
            scores.subtract(w for z in observed for w in z['positive'])
            print('[BETWEEN]',target,panel,len(observed),'cohorts',Counter(z['cohort'] for z in observed),'lost_terms',sum(n==0 for n in scores.values()))
        print('[BETWEEN]',target,'including blind groups',len(touched))
    for target in ['core','cut','reserve']:
        subjects0={v['word']:v for v in rows(ROOT8/(target+'.evidence.jsonl'))}
        other={'core':[],'cut':['core','general','phone'],'reserve':['core','general','cut','phone']}[target]
        earlier={w for p in other for z in data[p] for w in subjects0 if w in z['ref']}
        old={w for w,v in subjects0.items() if v['previous']}
        val=rows(Path('../tiantai_ready_1214/validation.jsonl'))
        touched={w for z in val for w in subjects0 if w in norm(z['text'].split('<asr_text>')[-1])}
        group={w:dict(exposed_to_previous_panels=w in old,earlier_r08=w in earlier,validation=w in touched) for w in subjects0}
        info=dict(total=len(group),before_r08_nonzero=len(old),previous_r08=len(earlier),legacy_validation=len(touched),all_clear=len(set(group)-earlier-old),strict_text=len(set(group)-earlier))
        print('[STATUS]',target,info,flush=True)
        json8(target+'.contacts.private.json',group)
if __name__=='__main__':run()
