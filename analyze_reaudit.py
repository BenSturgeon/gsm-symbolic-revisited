import json, collections, math, glob, os
B="/mnt/HC_Volume_105554660/gsm_symbolic_eval"
GD=f"{B}/data/generated_data"; R=f"{B}/results"
def load(p): return [json.loads(l) for l in open(p) if l.strip()]
opus={(r["id"],r["instance"]):r["verdict"] for r in load(f"{GD}/GSM_noop_final_audit.jsonl")}
g55={(r["id"],r["instance"]):r["verdict"] for r in load(f"{GD}/GSM_noop_final_audit_gpt55.jsonl")}
keys=[k for k in opus if k in g55]
print(f"compared n={len(keys)}  (opus_total={len(opus)} gpt55_total={len(g55)})")
labels=["TRULY_IRRELEVANT","AMBIGUOUS","ACTUALLY_RELEVANT"]
def norm(v): return v if v in labels else "OTHER/ERR"
# confusion
cm=collections.Counter((norm(opus[k]),norm(g55[k])) for k in keys)
print("\nConfusion (rows=Opus, cols=GPT-5.5):")
cols=labels+["OTHER/ERR"]
print(f"{'':22}"+"".join(f"{c[:14]:>16}" for c in cols))
for ro in cols:
    print(f"{ro:22}"+"".join(f"{cm.get((ro,co),0):>16}" for co in cols))
# KEY: agreement on Opus-kept 289
kept=[k for k in keys if opus[k]=="TRULY_IRRELEVANT"]
agree=sum(1 for k in kept if g55[k]=="TRULY_IRRELEVANT")
print(f"\n*** Of Opus's {len(kept)} TRULY_IRRELEVANT (the kept/filtered set):")
gg=collections.Counter(norm(g55[k]) for k in kept)
for l in cols: print(f"     GPT-5.5 says {l:18}: {gg.get(l,0):4d} ({gg.get(l,0)/len(kept)*100:.1f}%)")
print(f"     => independent agreement on irrelevance = {agree}/{len(kept)} = {agree/len(kept)*100:.1f}%")
# Cohen's kappa (3-class, on rows with valid labels both)
vk=[k for k in keys if norm(opus[k]) in labels and norm(g55[k]) in labels]
po=sum(1 for k in vk if opus[k]==g55[k])/len(vk)
mo=collections.Counter(opus[k] for k in vk); mg=collections.Counter(g55[k] for k in vk)
pe=sum((mo[l]/len(vk))*(mg[l]/len(vk)) for l in labels)
print(f"\nRaw agreement (3-class)={po*100:.1f}%  Cohen's kappa={(po-pe)/(1-pe):.3f}  (n={len(vk)})")
# intersection set: both call TRULY_IRRELEVANT
inter=set(k for k in keys if opus[k]=="TRULY_IRRELEVANT" and g55[k]=="TRULY_IRRELEVANT")
print(f"\nStricter set (BOTH judges TRULY_IRRELEVANT): n={len(inter)}")
def wilson(k,n):
    if n==0:return(0,0,0)
    p=k/n;z=1.96;d=1+z*z/n
    c=(p+z*z/(2*n))/d;h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return p,c-h,c+h
print("\nModel accuracy on each set (unfiltered 917 / Opus-filtered 289 / BOTH-agree intersection):")
for model,fn in [("Opus 4.6","claude_opus_4_6"),("Haiku 4.5","claude_haiku_4_5_20251001"),("GPT-4o","gpt_4o"),("GPT-5.4","gpt_5.4")]:
    path=f"{R}/gsm_noop_final/{fn}.jsonl"
    if not os.path.exists(path): continue
    rows={ (r["question_id"],r["instance"]):r["correct"] for r in load(path)}
    out=[]
    for name,ks in [("unfilt",set(rows)),("opus289",set(kept)),("both%d"%len(inter),inter)]:
        kk=[rows[k] for k in ks if k in rows]
        n=len(kk);c=sum(kk);p,lo,hi=wilson(c,n)
        out.append(f"{name}: {c}/{n}={p*100:.1f}% [{lo*100:.1f},{hi*100:.1f}]")
    print(f"  {model:9} | "+" | ".join(out))
