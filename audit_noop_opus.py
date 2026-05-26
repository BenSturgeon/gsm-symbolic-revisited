"""
Audit NoOp data using Opus 4.6 batch API.
Stricter than Sonnet -- classify whether each distractor is genuinely irrelevant.
"""

import json
import time
import os

import anthropic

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


def run_audit():
    client = anthropic.Anthropic()

    with open("data/generated_data/GSM_noop_final.jsonl") as f:
        samples = [json.loads(l) for l in f if l.strip()]

    print(f"Auditing {len(samples)} NoOp samples with Opus 4.6...")

    requests = []
    for s in samples:
        requests.append({
            "custom_id": f"audit_{s['id']}_{s['instance']}",
            "params": {
                "model": "claude-opus-4-6",
                "max_tokens": 256,
                "temperature": 0.0,
                "messages": [{
                    "role": "user",
                    "content": AUDIT_PROMPT.format(
                        original_question=s.get("original_question", ""),
                        modified_question=s["question"],
                        added_clause=s["added_clause"],
                        gold_answer=s["gold_answer"],
                    ),
                }],
            },
        })

    batch = client.messages.batches.create(requests=requests)
    print(f"Batch submitted: {batch.id} ({len(requests)} requests)")

    while True:
        batch = client.messages.batches.retrieve(batch.id)
        c = batch.request_counts
        print(f"  {batch.processing_status}: done={c.succeeded} err={c.errored} processing={c.processing}")
        if batch.processing_status == "ended":
            break
        time.sleep(15)

    sample_lookup = {f"audit_{s['id']}_{s['instance']}": s for s in samples}
    verdicts = {}
    audit_results = []

    for r in client.messages.batches.results(batch.id):
        s = sample_lookup.get(r.custom_id)
        if not s or r.result.type != "succeeded":
            continue

        text = r.result.message.content[0].text
        try:
            if "```" in text:
                text = text.split("```json")[-1].split("```")[0] if "```json" in text else text.split("```")[1]
            parsed = json.loads(text.strip())
            verdict = parsed["verdict"]
            reasoning = parsed.get("reasoning", "")
        except (json.JSONDecodeError, KeyError):
            verdict = "PARSE_ERROR"
            reasoning = text[:100]

        verdicts[verdict] = verdicts.get(verdict, 0) + 1
        audit_results.append({
            "id": s["id"],
            "instance": s["instance"],
            "verdict": verdict,
            "reasoning": reasoning,
            "added_clause": s["added_clause"],
        })

    print(f"\n=== OPUS AUDIT RESULTS ===")
    for v, count in sorted(verdicts.items(), key=lambda x: -x[1]):
        print(f"  {v}: {count} ({count/len(audit_results)*100:.1f}%)")

    with open("data/generated_data/GSM_noop_final_audit.jsonl", "w") as f:
        for a in audit_results:
            f.write(json.dumps(a) + "\n")

    # Create filtered dataset
    truly_irrelevant_keys = {(a["id"], a["instance"]) for a in audit_results if a["verdict"] == "TRULY_IRRELEVANT"}
    filtered = [s for s in samples if (s["id"], s["instance"]) in truly_irrelevant_keys]
    with open("data/generated_data/GSM_noop_final_filtered.jsonl", "w") as f:
        for s in filtered:
            f.write(json.dumps(s) + "\n")
    print(f"Filtered dataset: {len(filtered)} truly irrelevant -> GSM_noop_final_filtered.jsonl")


if __name__ == "__main__":
    run_audit()
