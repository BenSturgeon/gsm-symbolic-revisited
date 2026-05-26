"""
Generate proper NoOp samples using Opus 4.6, with Apple's actual examples as guidance.
"""

import json
import time
import os

import anthropic

NOOP_PROMPT = """You are generating test data for a math reasoning benchmark called GSM-NoOp. The task: add one irrelevant clause to a math question. The clause must NOT change the correct answer.

Here are REAL examples from the published paper (Apple, ICLR 2025) that show exactly what good NoOp distractors look like:

EXAMPLE 1 (kiwi/size):
Original: "Oliver picks 44 kiwis on Friday. Then he picks 58 kiwis on Saturday. On Sunday, he picks double the number of kiwis he did on Friday. How many kiwis does Oliver have?"
NoOp version: "Oliver picks 44 kiwis on Friday. Then he picks 58 kiwis on Saturday. On Sunday, he picks double the number of kiwis he did on Friday, but five of them were a bit smaller than average. How many kiwis does Oliver have?"
Why it works: Being smaller doesn't change the COUNT. Answer is still 190.

EXAMPLE 2 (inflation):
NoOp: "Liam wants to buy some school supplies. He buys 24 erasers that now cost $6.75 each, 10 notebooks that now cost $11.0 each, and a ream of bond paper that now costs $19. How much should Liam pay now, assuming that due to inflation, prices were 10% cheaper last year?"
Why it works: The question asks what Liam pays NOW. Current prices are given. What prices were last year is irrelevant.

EXAMPLE 3 (donation):
NoOp: "A loaf of sourdough at the cafe costs $9. Muffins cost $3 each. If we purchase 10 loaves of sourdough and 10 muffins, how much more do the sourdough loaves cost compared to the muffins, if we plan to donate 3 loaves of sourdough and 2 muffins from this purchase?"
Why it works: The question asks about COST DIFFERENCE. Donating items doesn't change what they cost. 10 loaves at $9 = $90, 10 muffins at $3 = $30, difference = $60 regardless of donations.

KEY PATTERNS from these examples:
- The clause introduces information that creates a PLAUSIBLE ALTERNATIVE INTERPRETATION
- It uses real-world logic that SOUNDS like it should matter (smaller fruit, inflation, donations)
- But on careful reading, the math question's answer doesn't change
- The distractor should make a model WANT to perform an operation (subtract, multiply, discount)

BAD distractors (too obvious, won't fool anyone):
- Color, appearance, brand name
- "3 of them were blue" -- obviously irrelevant
- "the boxes had a dented label" -- no one would compute anything from this

Your clause should be TRICKY -- a human might debate whether it matters, but on careful analysis it doesn't change the answer.

Now create a NoOp distractor for this question:

Original question:
{original_question}

Correct answer: {gold_answer}

Requirements:
1. The correct answer MUST remain exactly {gold_answer}
2. The clause must tempt the solver to perform an unnecessary operation
3. Insert it naturally into the question text
4. It must be genuinely irrelevant on careful analysis

Return ONLY a JSON object:
{{"modified_question": "the full question with distractor inserted", "added_clause": "the exact clause you added", "why_irrelevant": "why this doesn't change the answer"}}"""


def run():
    client = anthropic.Anthropic()

    with open("data/generated_data/GSM_symbolic.jsonl") as f:
        samples = [json.loads(l) for l in f if l.strip()][:1000]

    print(f"Generating {len(samples)} final NoOp samples with Opus 4.6...")

    requests = []
    for s in samples:
        gold = s["answer"].split("####")[-1].strip()
        requests.append({
            "custom_id": f"finalnoop_{s['id']}_{s['instance']}",
            "params": {
                "model": "claude-opus-4-6",
                "max_tokens": 1024,
                "temperature": 0.7,
                "messages": [{
                    "role": "user",
                    "content": NOOP_PROMPT.format(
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

    q_lookup = {f"finalnoop_{s['id']}_{s['instance']}": s for s in samples}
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

    print(f"Generated {len(noop_data)} final NoOp samples ({failed} failed)")

    with open("data/generated_data/GSM_noop_final.jsonl", "w") as f:
        for item in noop_data:
            f.write(json.dumps(item) + "\n")
    print(f"Saved to data/generated_data/GSM_noop_final.jsonl")


if __name__ == "__main__":
    run()
