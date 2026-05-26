"""
Generate hard/adversarial NoOp samples v2.

The key insight from Apple's paper: the distractor should use language that
SOUNDS operational ("smaller", "fewer", "only", "less than") applied to a
property that DOESN'T affect the calculation.

Apple's example: "but five of them were a bit smaller than average"
- "five" = specific number (bait)
- "smaller" = sounds like it reduces something
- "than average" = but it's about SIZE not COUNT

The distractor should make a reader WANT to subtract/modify, but a careful
reader would realize it doesn't change the answer.
"""

import json
import time
import os

import anthropic

HARD_NOOP_V2_PROMPT = """You are an expert at creating tricky math problems. You need to add ONE clause to this math question that will fool AI models into doing an unnecessary calculation.

Study this example from a published paper:

ORIGINAL: "Oliver picks 44 kiwis on Friday. Then he picks 58 kiwis on Saturday. On Sunday, he picks double the number of kiwis he did on Friday. How many kiwis does Oliver have?"
MODIFIED: "Oliver picks 44 kiwis on Friday. Then he picks 58 kiwis on Saturday. On Sunday, he picks double the number of kiwis he did on Friday, but five of them were a bit smaller than average. How many kiwis does Oliver have?"

Why this works: "five" is a specific number that begs to be subtracted. "Smaller" sounds like it should matter. But being smaller doesn't change the COUNT. The answer is still 190, not 185.

Now do the same for this question. Your clause MUST:
1. Include a specific number
2. Use words that sound like a math operation should happen ("smaller", "fewer", "lighter", "shorter", "less experienced", "newer", "younger", "weaker", "thinner", "cheaper")
3. Describe a QUALITY/ATTRIBUTE that doesn't change the quantity being calculated
4. Be inserted naturally mid-sentence, not tacked on at the end
5. NOT actually change the answer -- the property must be genuinely irrelevant

DO NOT use clauses about:
- Items being lost, removed, broken, missing, or unavailable (these change counts)
- Items being stored elsewhere or not present (these change what's being counted)
- Capacity limits or constraints
- Things being unripe, unpickable, or unusable (these change available quantity)
- Color (too obviously irrelevant -- not tricky enough)

Original question:
{original_question}

Correct answer (must remain exactly this): {gold_answer}

Return ONLY a JSON object:
{{"modified_question": "...", "added_clause": "...", "why_irrelevant": "..."}}"""


def run():
    client = anthropic.Anthropic()

    with open("data/generated_data/GSM_symbolic.jsonl") as f:
        samples = [json.loads(l) for l in f if l.strip()][:1000]

    print(f"Generating {len(samples)} hard v2 NoOp samples...")

    requests = []
    for s in samples:
        gold = s["answer"].split("####")[-1].strip()
        requests.append({
            "custom_id": f"hardv2_{s['id']}_{s['instance']}",
            "params": {
                "model": "claude-sonnet-4-6",
                "max_tokens": 1024,
                "temperature": 0.8,
                "messages": [{
                    "role": "user",
                    "content": HARD_NOOP_V2_PROMPT.format(
                        original_question=s["question"],
                        gold_answer=gold,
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

    q_lookup = {f"hardv2_{s['id']}_{s['instance']}": s for s in samples}
    noop_data = []
    failed = 0

    for r in client.messages.batches.results(batch.id):
        s = q_lookup.get(r.custom_id)
        if not s or r.result.type != "succeeded":
            failed += 1
            continue

        text = r.result.message.content[0].text
        try:
            if "```" in text:
                text = text.split("```json")[-1].split("```")[0] if "```json" in text else text.split("```")[1]
            parsed = json.loads(text.strip())
            gold = s["answer"].split("####")[-1].strip().replace(",", "").rstrip("%")
            noop_data.append({
                "id": s["id"],
                "instance": s["instance"],
                "original_question": s["question"],
                "question": parsed["modified_question"],
                "answer": s["answer"],
                "gold_answer": float(gold),
                "added_clause": parsed.get("added_clause", ""),
                "why_irrelevant": parsed.get("why_irrelevant", ""),
                "original_id": s.get("original_id", s["id"]),
            })
        except (json.JSONDecodeError, KeyError, ValueError):
            failed += 1

    print(f"Generated {len(noop_data)} hard v2 NoOp samples ({failed} failed)")

    with open("data/generated_data/GSM_noop_hard.jsonl", "w") as f:
        for item in noop_data:
            f.write(json.dumps(item) + "\n")
    print(f"Saved to data/generated_data/GSM_noop_hard.jsonl")


if __name__ == "__main__":
    run()
