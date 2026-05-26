import json, collections, random, math
random.seed(0); R="results"; GD="data/generated_data"
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
opus={(r["id"],r["instance"]):r["verdict"] for r in load(f"{GD}/GSM_noop_100_audit.jsonl")}
g55 ={(r["id"],r["instance"]):r["verdict"] for r in load(f"{GD}/GSM_noop_100_audit_gpt55.jsonl")}
ks=[k for k in opus if k in g55]
print(f"compared={len(ks)}")
print("Opus verdicts:",dict(collections.Counter(opus[k] for k in ks)))
print("GPT55 verdicts:",dict(collections.Counter(g55[k] for k in ks)))
okept=[k for k in ks if opus[k]=="TRULY_IRRELEVANT"]
gkept=[k for k in ks if g55[k]=="TRULY_IRRELEVANT"]
both=[k for k in ks if opus[k]=="TRULY_IRRELEVANT" and g55[k]=="TRULY_IRRELEVANT"]
print(f"Opus kept={len(okept)} GPT55 kept={len(gkept)} both={len(both)}")
print(f"of Opus-kept, GPT55 also TRULY_IRRELEVANT: {sum(1 for k in okept if g55[k]=='TRULY_IRRELEVANT')}/{len(okept)} = {sum(1 for k in okept if g55[k]=='TRULY_IRRELEVANT')/len(okept)*100:.1f}%")
lab=["TRULY_IRRELEVANT","AMBIGUOUS","ACTUALLY_RELEVANT"]
vk=[k for k in ks if opus[k] in lab and g55[k] in lab]
po=sum(1 for k in vk if opus[k]==g55[k])/len(vk)
mo=collections.Counter(opus[k] for k in vk); mg=collections.Counter(g55[k] for k in vk)
pe=sum((mo[l]/len(vk))*(mg[l]/len(vk)) for l in lab)
print(f"raw agreement={po*100:.1f}%  kappa={(po-pe)/(1-pe):.3f}")
# how many GPT55 call actually-relevant among Opus-kept
print("GPT55 ACTUALLY_RELEVANT among Opus-kept:",sum(1 for k in okept if g55[k]=="ACTUALLY_RELEVANT"))
# stats on gpt55-filtered eval
def by_tmpl(p):
    d=collections.defaultdict(list)
    for r in load(p): d[r["question_id"]].append(1 if r["correct"] else 0)
    return d
def acc(d): rows=[x for v in d.values() for x in v]; return sum(rows)/len(rows)
def cb(d,reps=10000):
    t=list(d); a=[]
    for _ in range(reps):
        s=[d[random.choice(t)] for _ in t]; rw=[x for v in s for x in v]; a.append(sum(rw)/len(rw))
    a.sort(); return a[int(.025*reps)]*100,a[int(.975*reps)]*100
def db(b,n,reps=10000):
    t=[k for k in b if k in n]; ds=[]
    for _ in range(reps):
        s=[random.choice(t) for _ in t]; bb=[x for k in s for x in b[k]]; nn=[x for k in s for x in n[k]]
        ds.append(sum(bb)/len(bb)-sum(nn)/len(nn))
    ds.sort(); return ds[int(.025*reps)]*100,ds[int(.975*reps)]*100
pertmpl={}
print("\n--- GPT-5.5-audited eval ---")
for nm,fn in [("Opus 4.6","claude_opus_4_6"),("Haiku 4.5","claude_haiku_4_5_20251001"),("GPT-4o","gpt_4o")]:
    base=by_tmpl(f"{R}/gsm_symbolic_100/{fn}.jsonl"); unf=by_tmpl(f"{R}/gsm_noop_100/{fn}.jsonl"); fil=by_tmpl(f"{R}/gsm_noop_100_filtered_gpt55/{fn}.jsonl")
    pertmpl[nm]={"baseline":[sum(v)/len(v)*100 for v in base.values()],"unaudited":[sum(v)/len(v)*100 for v in unf.values()],"audited":[sum(v)/len(v)*100 for v in fil.values()]}
    dl,dh=db(base,fil)
    print(f"{nm}: base {acc(base)*100:.1f} | unaud {acc(unf)*100:.1f} | gpt55-aud {acc(fil)*100:.1f} (n={sum(len(v) for v in fil.values())},T={len(fil)}) CI{cb(fil)} | DROP_aud {(acc(base)-acc(fil))*100:.1f}pp[{dl:.1f},{dh:.1f}]")
json.dump(pertmpl,open("/tmp/pertmpl_gpt55.json","w"))
