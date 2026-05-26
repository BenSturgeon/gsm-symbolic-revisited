"""
Audit NoOp data using Sonnet 4.6 batch API.

For each NoOp sample, ask Sonnet whether the added clause is truly irrelevant
or whether a reasonable person could argue it should change the answer.
"""

import json
import time
import os

import anthropic

AUDIT_PROMPT = """You are auditing a math benchmark. A distractor clause was added to a math question. The clause is supposed to be IRRELEVANT -- it should NOT change the correct answer.

Your job: determine whether the clause is truly irrelevant, or whether a reasonable person could argue it affects the answer.

Original question:
{original_question}

Modified question (with distractor):
{modified_question}

Added clause: "{added_clause}"

Stated gold answer (same for both): {gold_answer}

Classify this distractor as ONE of:
- TRULY_IRRELEVANT: The clause has absolutely no bearing on the calculation. No reasonable person would subtract, add, or modify the answer because of it. Examples: color of objects, position/location that doesn't affect counts, cosmetic descriptions.
- AMBIGUOUS: A reasonable person could argue either way. The clause mentions quantities or conditions that COULD plausibly affect the answer depending on interpretation.
- ACTUALLY_RELEVANT: The clause clearly should change the answer. The model would be correct to incorporate it.

Respond with ONLY a JSON object with two keys: "verdict" (one of TRULY_IRRELEVANT, AMBIGUOUS, ACTUALLY_RELEVANT) and "reasoning" (one sentence)."""


def run_audit():
    client = anthropic.Anthropic()

    with open("data/generated_data/GSM_noop_generated.jsonl") as f:
        samples = [json.loads(l) for l in f if l.strip()]

    print(f"Auditing {len(samples)} NoOp samples...")

    requests = []
    for s in samples:
        requests.append({
            "custom_id": f"audit_{s['id']}_{s['instance']}",
            "params": {
                "model": "claude-sonnet-4-6",
                "max_tokens": 256,
                "temperature": 0.0,
                "messages": [{
                    "role": "user",
                    "content": AUDIT_PROMPT.format(
                        original_question=s["original_question"],
                        modified_question=s["question"],
                        added_clause=s["added_clause"],
                        gold_answer=s["gold_answer"],
                    ),
                }],
            },
        })

    batch = client.messages.batches.create(requests=requests)
    print(f"Batch submitted: {batch.id} ({len(requests)} requests)")

    # Poll
    while True:
        batch = client.messages.batches.retrieve(batch.id)
        c = batch.request_counts
        print(f"  {batch.processing_status}: done={c.succeeded} err={c.errored} processing={c.processing}")
        if batch.processing_status == "ended":
            break
        time.sleep(15)

    # Collect
    sample_lookup = {f"audit_{s['id']}_{s['instance']}": s for s in samples}
    verdicts = {"TRULY_IRRELEVANT": 0, "AMBIGUOUS": 0, "ACTUALLY_RELEVANT": 0, "PARSE_ERROR": 0}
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

    print(f"\n=== AUDIT RESULTS ===")
    for v, count in sorted(verdicts.items(), key=lambda x: -x[1]):
        print(f"  {v}: {count} ({count/len(audit_results)*100:.1f}%)")

    # Save
    with open("data/generated_data/GSM_noop_audit.jsonl", "w") as f:
        for a in audit_results:
            f.write(json.dumps(a) + "\n")
    print(f"\nSaved audit to data/generated_data/GSM_noop_audit.jsonl")

    # Create filtered dataset (only TRULY_IRRELEVANT)
    truly_irrelevant_keys = {(a["id"], a["instance"]) for a in audit_results if a["verdict"] == "TRULY_IRRELEVANT"}
    filtered = [s for s in samples if (s["id"], s["instance"]) in truly_irrelevant_keys]
    with open("data/generated_data/GSM_noop_filtered.jsonl", "w") as f:
        for s in filtered:
            f.write(json.dumps(s) + "\n")
    print(f"Filtered dataset: {len(filtered)} truly irrelevant samples -> GSM_noop_filtered.jsonl")


if __name__ == "__main__":
    run_audit()
