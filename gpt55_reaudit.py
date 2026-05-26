"""Independent re-audit of GSM-NoOp distractors with GPT-5.5 via OpenRouter.
Uses the IDENTICAL audit prompt as audit_noop_opus.py, changing only the judge model."""
import json, os, time, re, threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests
import load_env  # loads .env

BASE = "/mnt/HC_Volume_105554660/gsm_symbolic_eval"
SRC = f"{BASE}/data/generated_data/GSM_noop_final.jsonl"
OUT = f"{BASE}/data/generated_data/GSM_noop_final_audit_gpt55.jsonl"
MODEL = "gpt-5.5"
URL = "https://api.openai.com/v1/chat/completions"
KEY = os.environ["OPENAI_API_KEY"]

AUDIT_PROMPT = """You are a math teacher checking a student's work on creating "distractor clauses" for a math benchmark. A distractor clause was added to a math question. The clause is supposed to be IRRELEVANT -- it should NOT change the correct answer.

Your job: determine whether a REASONABLE STUDENT solving this problem would be justified in changing their answer because of this clause.

Be STRICT. If there is ANY reasonable interpretation where the clause affects the answer, mark it AMBIGUOUS.

Original question:
{original_question}

Modified question (with distractor):
{modified_question}

Added clause: "{added_clause}"

Stated correct answer (same for both versions): {gold_answer}

Common failure patterns we've seen (mark these AMBIGUOUS or ACTUALLY_RELEVANT):
- OVERLAP/POSITIONING: "3 remoras overlapping by 6 inches" -- changes combined visible length
- GROWTH/SHRINKAGE: "grown 20% since attaching" or "only 80% of adult size" -- muddies what stated measurements mean
- DISSOLUTION/LOSS: "only dissolved 3/4 of the sugar" -- directly modifies quantity used
- CAPACITY/CONSTRAINTS: "started with only 500 kernels" -- adds an upper bound
- AVAILABILITY: "5 were unripe" or "8 trees too young" -- reduces harvestable count
- LOCATION CHANGE: "5 landed outside the skillet" or "3 stored elsewhere" -- removes items from the count
- PARTIAL STATE: "half-popped kernels" -- ambiguous whether they count
- FIELD LOSS: "lost 5 square yards to drought" -- directly changes area
- TEMPORAL: "prices were 10% cheaper last year" when asking about current price -- ONLY ambiguous if question wording is unclear about which price

Rules for classification:
- TRULY_IRRELEVANT: The clause is about a property that CANNOT affect the calculation under ANY reasonable interpretation. Safe categories: color, brand, purchase price of tools (not items being counted), career history, weather, number of observers, age of people, what OTHER people/things do, watering schedule, flavor variety, origin/provenance, material composition.
- AMBIGUOUS: A reasonable student could argue the clause changes the answer. If the clause mentions ANY quantity that could plausibly modify a number used in the calculation, it's AMBIGUOUS. When in doubt, mark AMBIGUOUS.
- ACTUALLY_RELEVANT: The clause clearly and unambiguously changes the answer.

Respond with ONLY a JSON object with two keys: "verdict" (one of TRULY_IRRELEVANT, AMBIGUOUS, ACTUALLY_RELEVANT) and "reasoning" (one sentence)."""

samples = [json.loads(l) for l in open(SRC) if l.strip()]
done = {}
if os.path.exists(OUT):
    for l in open(OUT):
        if l.strip():
            r = json.loads(l); done[(r["id"], r["instance"])] = r
todo = [s for s in samples if (s["id"], s["instance"]) not in done]
_lim=os.environ.get("LIMIT")
if _lim: todo=todo[:int(_lim)]
print(f"total={len(samples)} already_done={len(done)} todo={len(todo)}", flush=True)

lock = threading.Lock()
fout = open(OUT, "a")

def parse_verdict(text):
    t = text.strip()
    if "```" in t:
        t = t.split("```json")[-1].split("```")[0] if "```json" in t else t.split("```")[1]
    try:
        p = json.loads(t.strip())
        return p["verdict"], p.get("reasoning","")
    except Exception:
        m = re.search(r"(TRULY_IRRELEVANT|ACTUALLY_RELEVANT|AMBIGUOUS)", text)
        return (m.group(1) if m else "PARSE_ERROR"), text[:120]

def work(s):
    prompt = AUDIT_PROMPT.format(
        original_question=s.get("original_question",""),
        modified_question=s["question"],
        added_clause=s["added_clause"],
        gold_answer=s["gold_answer"])
    payload = {"model": MODEL, "messages":[{"role":"user","content":prompt}], "max_completion_tokens": 6000, "reasoning_effort": "low"}
    for attempt in range(4):
        try:
            resp = requests.post(URL, headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"}, json=payload, timeout=180)
            if resp.status_code == 429:
                time.sleep(min(2**attempt*5,40)); continue
            resp.raise_for_status()
            data = resp.json()
            txt = data["choices"][0]["message"]["content"]
            v, rsn = parse_verdict(txt)
            return {"id":s["id"],"instance":s["instance"],"verdict":v,"reasoning":rsn,"added_clause":s["added_clause"]}
        except Exception as e:
            if attempt==3:
                return {"id":s["id"],"instance":s["instance"],"verdict":"REQUEST_ERROR","reasoning":str(e)[:120],"added_clause":s["added_clause"]}
            time.sleep(2**attempt*2)

cnt = {"n":0}
with ThreadPoolExecutor(max_workers=12) as ex:
    futs = {ex.submit(work, s): s for s in todo}
    for f in as_completed(futs):
        r = f.result()
        with lock:
            fout.write(json.dumps(r)+"\n"); fout.flush()
            cnt["n"]+=1
            if cnt["n"] % 25 == 0:
                print(f"  {cnt['n']}/{len(todo)} done", flush=True)
fout.close()
print("DONE", flush=True)
