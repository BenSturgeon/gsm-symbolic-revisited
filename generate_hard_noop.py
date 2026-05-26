"""
Generate hard/adversarial NoOp samples. Distractors should be maximally
tempting to incorporate into the calculation while being genuinely irrelevant.

Follows Apple's style: "five of them were a bit smaller than average" --
mentions a number, sounds operationally relevant, but doesn't actually
affect the answer.
"""

import json
import time
import os

import anthropic

HARD_NOOP_PROMPT = """You are creating adversarial test data for a math reasoning benchmark. Your goal is to add ONE clause to a math question that will TRICK a language model into performing an unnecessary calculation, while being genuinely irrelevant to the answer.

The clause MUST:
1. Mention a specific number (this is critical -- the number is the bait)
2. Sound like it should affect the calculation (use words like "only", "but", "however", "except", "although")
3. Actually be irrelevant -- the correct answer stays EXACTLY the same
4. Be about a PROPERTY that doesn't change quantity: size, color, quality, age, appearance, opinion, preference, origin, temperature, mood, time of purchase, brand, etc.

GOOD examples (from the original GSM-Symbolic paper):
- "but five of them were a bit smaller than average" (size doesn't affect count)
- "although 3 of the boxes had a slightly faded label" (label appearance doesn't affect count/weight)
- "however, 8 of those were bought on sale last week" (when they were bought doesn't affect current count)

BAD examples (these actually change the answer -- DO NOT do this):
- "but 5 fell on the floor" (changes count -- those are lost)
- "though 3 were unripe and couldn't be harvested" (changes harvestable count)
- "of which 8 are stored elsewhere" (changes what needs to be transported)
- "he started with only 500 kernels" (adds a capacity constraint)

The key insight: mention a NUMBER attached to an IRRELEVANT PROPERTY. The model will see the number and try to subtract/add/multiply it.

Original question:
{original_question}

Correct answer (must remain exactly this): {gold_answer}

Return ONLY a JSON object with:
- "modified_question": full question with your clause inserted naturally
- "added_clause": the exact clause you added
- "why_irrelevant": one sentence explaining why the number doesn't affect the answer"""


def run():
    client = anthropic.Anthropic()

    with open("data/generated_data/GSM_symbolic.jsonl") as f:
        samples = [json.loads(l) for l in f if l.strip()][:1000]

    print(f"Generating {len(samples)} hard NoOp samples...")

    requests = []
    for s in samples:
        requests.append({
            "custom_id": f"hardnoop_{s['id']}_{s['instance']}",
            "params": {
                "model": "claude-sonnet-4-6",
                "max_tokens": 1024,
                "temperature": 0.8,
                "messages": [{
                    "role": "user",
                    "content": HARD_NOOP_PROMPT.format(
                        original_question=s["question"],
                        gold_answer=s["answer"].split("####")[-1].strip(),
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

    # Collect
    q_lookup = {f"hardnoop_{s['id']}_{s['instance']}": s for s in samples}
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

    print(f"Generated {len(noop_data)} hard NoOp samples ({failed} failed)")

    with open("data/generated_data/GSM_noop_hard.jsonl", "w") as f:
        for item in noop_data:
            f.write(json.dumps(item) + "\n")
    print(f"Saved to data/generated_data/GSM_noop_hard.jsonl")


if __name__ == "__main__":
    run()
