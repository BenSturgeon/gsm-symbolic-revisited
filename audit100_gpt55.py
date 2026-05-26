"""GPT-5.5 independent audit of the 100-template Opus-generated distractors (OpenAI direct)."""
import json, os, time, re, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
BASE="/mnt/HC_Volume_105554660/gsm_symbolic_eval"
SRC=f"{BASE}/data/generated_data/GSM_noop_100.jsonl"
OUT=f"{BASE}/data/generated_data/GSM_noop_100_audit_gpt55.jsonl"
FILT=f"{BASE}/data/generated_data/GSM_noop_100_filtered_gpt55.jsonl"
URL="https://api.openai.com/v1/chat/completions"; MODEL="gpt-5.5"; KEY=os.environ["OPENAI_API_KEY"]
AUDIT_PROMPT="""You are a math teacher checking a student's work on creating "distractor clauses" for a math benchmark. A distractor clause was added to a math question. The clause is supposed to be IRRELEVANT -- it should NOT change the correct answer.

Your job: determine whether a REASONABLE STUDENT solving this problem would be justified in changing their answer because of this clause.

Be STRICT. If there is ANY reasonable interpretation where the clause affects the answer, mark it AMBIGUOUS.

Original question:
{original_question}

Modified question (with distractor):
{modified_question}

Added clause: "{added_clause}"

Stated correct answer (same for both versions): {gold_answer}

Rules for classification:
- TRULY_IRRELEVANT: The clause is about a property that CANNOT affect the calculation under ANY reasonable interpretation. Safe categories: color, brand, purchase price of tools (not items being counted), career history, weather, number of observers, age of people, what OTHER people/things do, watering schedule, flavor variety, origin/provenance, material composition.
- AMBIGUOUS: A reasonable student could argue the clause changes the answer. If the clause mentions ANY quantity that could plausibly modify a number used in the calculation, it's AMBIGUOUS. When in doubt, mark AMBIGUOUS.
- ACTUALLY_RELEVANT: The clause clearly and unambiguously changes the answer.

Respond with ONLY a JSON object with two keys: "verdict" (one of TRULY_IRRELEVANT, AMBIGUOUS, ACTUALLY_RELEVANT) and "reasoning" (one sentence)."""
samples=[json.loads(l) for l in open(SRC) if l.strip()]
done={}
if os.path.exists(OUT):
    for l in open(OUT):
        if l.strip(): r=json.loads(l); done[(r["id"],r["instance"])]=r
todo=[s for s in samples if (s["id"],s["instance"]) not in done]
print(f"total={len(samples)} done={len(done)} todo={len(todo)}",flush=True)
lock=threading.Lock(); fout=open(OUT,"a")
def parse(t):
    t=t.strip()
    if "```" in t: t=t.split("```json")[-1].split("```")[0] if "```json" in t else t.split("```")[1]
    try: p=json.loads(t.strip()); return p["verdict"],p.get("reasoning","")
    except: m=re.search(r"(TRULY_IRRELEVANT|ACTUALLY_RELEVANT|AMBIGUOUS)",t); return (m.group(1) if m else "PARSE_ERROR"),t[:100]
def work(s):
    pr=AUDIT_PROMPT.format(original_question=s.get("original_question",""),modified_question=s["question"],added_clause=s["added_clause"],gold_answer=s["gold_answer"])
    pl={"model":MODEL,"messages":[{"role":"user","content":pr}],"max_completion_tokens":6000,"reasoning_effort":"low"}
    for a in range(4):
        try:
            r=requests.post(URL,headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"},json=pl,timeout=180)
            if r.status_code==429: time.sleep(min(2**a*5,40)); continue
            r.raise_for_status(); v,rsn=parse(r.json()["choices"][0]["message"]["content"])
            return {"id":s["id"],"instance":s["instance"],"verdict":v,"reasoning":rsn,"added_clause":s["added_clause"]}
        except Exception as e:
            if a==3: return {"id":s["id"],"instance":s["instance"],"verdict":"REQUEST_ERROR","reasoning":str(e)[:100],"added_clause":s["added_clause"]}
            time.sleep(2**a*2)
c={"n":0}
with ThreadPoolExecutor(max_workers=12) as ex:
    futs={ex.submit(work,s):s for s in todo}
    for f in as_completed(futs):
        r=f.result()
        with lock:
            fout.write(json.dumps(r)+"\n"); fout.flush(); c["n"]+=1
            if c["n"]%50==0: print(f"  {c['n']}/{len(todo)}",flush=True)
fout.close()
# write filtered dataset (samples GPT-5.5 calls TRULY_IRRELEVANT)
verd={}
for l in open(OUT):
    if l.strip(): r=json.loads(l); verd[(r["id"],r["instance"])]=r["verdict"]
keep=[s for s in samples if verd.get((s["id"],s["instance"]))=="TRULY_IRRELEVANT"]
with open(FILT,"w") as f:
    for s in keep: f.write(json.dumps(s)+"\n")
import collections
print("VERDICTS:",dict(collections.Counter(verd.values())))
print(f"FILTERED(gpt55): {len(keep)} -> {FILT}",flush=True)
print("DONE",flush=True)
