import json, collections, random, math, sys
random.seed(0)
R="results"
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
def by_tmpl(path):
    d=collections.defaultdict(list)
    for r in load(path): d[r["question_id"]].append(1 if r["correct"] else 0)
    return d
def acc(d): rows=[x for v in d.values() for x in v]; return sum(rows)/len(rows)
def cluster_boot(d,reps=10000):
    t=list(d); a=[]
    for _ in range(reps):
        s=[d[random.choice(t)] for _ in t]; rows=[x for v in s for x in v]; a.append(sum(rows)/len(rows))
    a.sort(); return a[int(.025*reps)]*100,a[int(.975*reps)]*100
def drop_boot(b,n,reps=10000):
    t=[k for k in b if k in n]; ds=[]
    for _ in range(reps):
        s=[random.choice(t) for _ in t]
        bb=[x for k in s for x in b[k]]; nn=[x for k in s for x in n[k]]
        ds.append(sum(bb)/len(bb)-sum(nn)/len(nn))
    ds.sort(); return ds[int(.025*reps)]*100,ds[int(.975*reps)]*100
models=[("Opus 4.6","claude_opus_4_6"),("Haiku 4.5","claude_haiku_4_5_20251001"),("GPT-4o","gpt_4o")]
pertmpl={}; 
print("set\tmodel\tn\tuniqT\tacc\tclustered95CI")
for nm,fn in models:
    base=by_tmpl(f"{R}/gsm_symbolic_100/{fn}.jsonl")
    unf =by_tmpl(f"{R}/gsm_noop_100/{fn}.jsonl")
    fil =by_tmpl(f"{R}/gsm_noop_100_filtered/{fn}.jsonl")
    pertmpl[nm]={"baseline":[sum(v)/len(v)*100 for v in base.values()],
                 "unaudited":[sum(v)/len(v)*100 for v in unf.values()],
                 "audited":[sum(v)/len(v)*100 for v in fil.values()]}
    for lbl,d in [("baseline",base),("unaudited",unf),("audited",fil)]:
        n=sum(len(v) for v in d.values()); lo,hi=cluster_boot(d)
        print(f"{lbl}\t{nm}\t{n}\t{len(d)}\t{acc(d)*100:.1f}\t[{lo:.1f},{hi:.1f}]")
    dl,dh=drop_boot(base,unf); fl,fh=drop_boot(base,fil)
    print(f"  DROP {nm}: unaud {(acc(base)-acc(unf))*100:.1f}pp[{dl:.1f},{dh:.1f}] | aud {(acc(base)-acc(fil))*100:.1f}pp[{fl:.1f},{fh:.1f}]")
json.dump(pertmpl,open("/tmp/pertmpl_100.json","w"))
# audit verdict counts
try:
    a=[json.loads(l) for l in open("data/generated_data/GSM_noop_100_audit.jsonl")]
    print("AUDIT:",dict(collections.Counter(x["verdict"] for x in a)))
except Exception as e: print("audit read err",e)
