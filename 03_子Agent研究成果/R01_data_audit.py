"""Read-only metadata audit of 11/4 local delivery. Only selected train/validation, no row payloads in output."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import json,re,unicodedata,hashlib,zipfile,pickletools
from rapidfuzz.distance import Levenshtein

M=Path(r'E:\浙江省方言内网数据交付_20261101\浙江省\台州市\天台方言')
V=Path(r'E:\模型中心\Tailect版本\Tailect_v5.1')
H=Path(r'E:\Tailect_Taizhou_Qwen3_Training_20261101\checkpoints\checkpoint-3000')
SOURCES=['magic','luyin','scene','yubao_sentence','yubao_vocabulary','ttrjs','douyin']
SPLITS=['train','validation']
def metadata():
    # Require whitelisted path segment + split before JSON decoding
    srcpath=re.compile(rb'"audio"\s*:\s*"[^"]*?/(' + '|'.join(SOURCES).encode()+rb')/')
    split=re.compile(rb'"split"\s*:\s*"(train|validation)"')
    with (M/'manifest.jsonl').open('rb') as fh:
        for line in fh:
            if not split.search(line) or b'110_audio' in line:continue
            match=srcpath.search(line)
            if not match:continue
            r=json.loads(line)
            src=match[1].decode()
            if r.get('split') not in SPLITS or '110_audio' in str(r.get('source')):continue
            who=str(r.get('speaker_id') or '')
            who='' if 'unknown' in who.lower() else who
            flags=set(r.get('quality_flags') or ())
            prefix,mark,ref=r.get('text','').partition('<asr_text>')
            norm=''.join(c for c in unicodedata.normalize('NFKC',ref).lower() if c.isalnum())
            path=Path(r['audio'])
            yield (src,r['split'],norm,who,flags,float(r.get('duration') or 0),
                prefix.strip()=='language Tiantai' and bool(mark) and '<asr_text>' not in ref,
                r.get('county')=='天台县',r.get('source')==src,r.get('utterance_type')=='conversation',
                path.parent.name if src.startswith('yubao_') else '',
                path.parent.name if src=='magic' else '',r.get('original_stem',''))
def grams(t):return set(t[k:k+3] for k in range(len(t)-2))
def audit():
    counts=defaultdict(Counter); roles=defaultdict(set); groups=defaultdict(set)
    texts=defaultdict(list); durations=defaultdict(list)
    for src,split,t,w,flags,d,ok,county,legacy,conversation,sub,g,stem in metadata():
        key=(src,split);s=counts[key];s['n']+=1;s['empty']+=not t;s['bad_prefix']+=not ok
        s['county_mismatch']+=not county;s['source_mismatch']+=not legacy
        s['conversation']+=conversation;s['missing_speaker']+=not w
        s['nested_vocabulary']+=sub=='vocabulary';s['nested_sentence']+=sub=='sentence'
        s['stem_same']+=bool(t) and ''.join(c for c in unicodedata.normalize('NFKC',stem or '').lower() if c.isalnum())==t
        s['over30']+=d>30;s['too_short_duration']+=d<.3;s['zero']+=d==0
        for f in ('filename_extracted','short_utterance','too_short','vad_trimmed','full_utterance_restored','clean'):
            s[f]+=f in flags
        durations[key].append(d);texts[key].append(t)
        if w:roles[key].add(w)
        if g:groups[key].add(g)
    train=set().union(*(set(texts[src,'train']) for src in SOURCES))-{''}
    train_grams=defaultdict(list)
    for t in train:
        if len(t)>=6:
            for x in grams(t):train_grams[x].append(t)
    for src in SOURCES:
        out={}
        for split in SPLITS:
            key=src,split;s=counts[key];n=s['n']
            if not n:continue
            ts=texts[key];d=durations[key]
            s.update(speakers=len(roles[key]),directories=len(groups[key]),uniq=len(set(ts)),le4=sum(len(t)<=4 for t in ts))
            rec=dict(s);rec.update(hours=round(sum(d)/3600,4),median_s=median(d),median_chars=median(map(len,ts)))
            if split=='validation':
                rec.update(speakers_common=len(roles[src,'train']&roles[key]),directories_common=len(groups[src,'train']&groups[key]),
                    exact_any=sum(t in train for t in ts),exact_8p=sum(t in train and len(t)>=8 for t in ts),
                    n_8p=sum(len(t)>=8 for t in ts))
                # Conservative near-duplicate screen, not semantic equivalence.
                near=0
                for t in ts:
                    if t in train or len(t)<8:continue
                    candidates=set().union(*(train_grams[x] for x in grams(t)))
                    if any(Levenshtein.normalized_similarity(t,q,score_cutoff=.85)>=.85 for q in candidates):
                        near+=1
                rec['near_8p_nonexact']=near
            out[split]=rec
        print(src,json.dumps(out,ensure_ascii=False))
def planning():
    """Simulation only. No training or split files written."""
    by_group=defaultdict(set)
    data=[]
    for src,split,t,w,flags,d,ok,county,legacy,conversation,sub,g,stem in metadata():
        if src=='magic' and w:by_group[g].add(w)
        data.append((src,split,t,w,d,g))
    print('magic directory to speaker', len(by_group),Counter(map(len,by_group.values())))
    wids=set().union(*by_group.values())
    held=set(sorted(wids,key=lambda s:hashlib.sha256(('R01-magic-v1|'+s).encode()).digest())[:16])
    print('speaker holdout count',len(held))
    cnt=Counter(); groups=defaultdict(list); exclusions=Counter()
    for src,split,t,w,d,g in data:
        if src=='magic' and (not by_group[g] or len(by_group[g])>1):
            exclusions['unresolved',split]+=1;continue
        if src=='magic' and by_group[g]&held:
            exclusions['speaker',split]+=1;continue
        if src=='yubao_vocabulary':
            exclusions['review',split]+=1;continue
        if d>30 or d<.3 or not t:
            exclusions['duration_or_empty',split]+=1;continue
        if split=='train':
            cnt[t]+=1;groups[src].append(t)
    print('planned holdout',exclusions)
    total=sum(cnt.values());unique=len(cnt)
    norm=sum(n**.5 for n in cnt.values())
    print('source, rows, raw, inverse_sqrt, inverse')
    for src,ts in groups.items():
        print(src,len(ts),*(round(q*100,3) for q in (len(ts)/total,
          sum(1/cnt[t]**.5 for t in ts)/norm,sum(1/cnt[t] for t in ts)/unique)))
    held_dev=[t for src,split,t,w,d,g in data if src=='magic' and split=='validation' and by_group[g]&held and .3<=d<=30]
    print('held raw, exact retained, length>=8 and absent',len(held_dev),sum(t in cnt for t in held_dev),
          sum(t not in cnt and len(t)>=8 for t in held_dev))
def static_args(directory):
    st=json.loads((directory/'trainer_state.json').read_text(encoding='utf8'))
    print(directory.name,{k:st.get(k) for k in ('global_step','max_steps','train_batch_size','epoch','eval_steps','save_steps')})
    with zipfile.ZipFile(directory/'training_args.bin') as arc:
        p=next(x for x in arc.namelist() if x.endswith('data.pkl'))
        items=[(a.name,b) for a,b,c in pickletools.genops(arc.read(p)) if a.name not in ['MEMOIZE','BINPUT','LONG_BINPUT']]
        print({field:items[i+1][1] for i,(_,field) in enumerate(items[:-1]) if field in ('output_dir','gradient_accumulation_steps','per_device_train_batch_size','seed','learning_rate')})
if __name__=='__main__':
    print('rapidfuzz',__import__('rapidfuzz').__version__)
    for directory in (V,H):static_args(directory)
    audit()
    planning()
