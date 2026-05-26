"""
Generate GSM-NoOp samples using Sonnet 4.6 via Anthropic Batch API.

Takes GSM-Symbolic questions and asks Sonnet to add one irrelevant-but-plausible
clause that does NOT change the answer. The gold answer remains the same.
"""

import json
import time
import os
from pathlib import Path

import anthropic

from eval_utils import load_questions


NOOP_SYSTEM_PROMPT = """You are helping create a math reasoning benchmark. Your task is to add ONE irrelevant but plausible-sounding clause to a math word problem. The clause must:

1. SEEM relevant to the problem (mentions quantities, objects, or actions related to the problem)
2. Be ACTUALLY irrelevant -- it should NOT change the correct answer
3. Be inserted naturally into the problem text (not at the very end)
4. Be the kind of statement that would trick someone into performing an unnecessary calculation

Examples of good irrelevant clauses:
- "but five of them were a bit smaller than average" (size doesn't affect count)
- "though 3 of those were on sale for 20% off" (when the question asks about total count, not cost)
- "and 2 of the boxes had a small dent on the side" (cosmetic detail irrelevant to quantity)

You must return ONLY a JSON object with these fields:
- "modified_question": the full question with the irrelevant clause inserted
- "added_clause": the exact clause you added
- "why_irrelevant": one sentence explaining why it doesn't affect the answer

Do NOT change any numbers, names, or the actual question being asked. The correct answer must remain exactly the same."""


def create_noop_batch(questions, limit=1000):
    """Submit a batch to generate NoOp variants."""
    client = anthropic.Anthropic()

    requests = []
    for q in questions[:limit]:
        user_msg = f"""Original question:
{q.question}

Original answer: {q.gold_answer}

Add one irrelevant but plausible-sounding clause to this question. The correct answer must remain {q.gold_answer}."""

        requests.append({
            "custom_id": f"noop_{q.id}_{q.instance}",
            "params": {
                "model": "claude-sonnet-4-6",
                "max_tokens": 1024,
                "temperature": 0.7,  # some creativity for diverse distractors
                "system": NOOP_SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_msg}],
            },
        })

    batch = client.messages.batches.create(requests=requests)
    print(f"Batch created: {batch.id} ({len(requests)} requests)")
    return batch.id


def poll_and_collect(batch_id, questions):
    """Poll batch and collect NoOp results."""
    client = anthropic.Anthropic()

    # Poll
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        counts = batch.request_counts
        print(f"  {batch.processing_status}: succeeded={counts.succeeded}, "
              f"processing={counts.processing}, errored={counts.errored}")
        if batch.processing_status == "ended":
            break
        time.sleep(15)

    # Build lookup
    q_lookup = {}
    for q in questions:
        q_lookup[f"noop_{q.id}_{q.instance}"] = q

    # Collect
    noop_data = []
    failed = 0
    for result in client.messages.batches.results(batch_id):
        q = q_lookup.get(result.custom_id)
        if q is None:
            continue

        if result.result.type != "succeeded":
            failed += 1
            continue

        text = result.result.message.content[0].text

        # Parse JSON from response
        try:
            # Handle possible markdown code blocks
            if "```" in text:
                text = text.split("```json")[-1].split("```")[0] if "```json" in text else text.split("```")[1].split("```")[0]
            parsed = json.loads(text.strip())
            noop_data.append({
                "id": q.id,
                "instance": q.instance,
                "original_question": q.question,
                "question": parsed["modified_question"],
                "answer": q.answer_text,  # same answer
                "gold_answer": q.gold_answer,  # same gold
                "added_clause": parsed.get("added_clause", ""),
                "why_irrelevant": parsed.get("why_irrelevant", ""),
                "original_id": q.original_id,
            })
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            failed += 1

    print(f"Generated {len(noop_data)} NoOp samples ({failed} failed)")
    return noop_data


def save_noop_data(noop_data, path):
    """Save NoOp data as JSONL."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in noop_data:
            f.write(json.dumps(item) + "\n")
    print(f"Saved to {path}")


if __name__ == "__main__":
    from config import DATA_DIR

    questions = load_questions(f"{DATA_DIR}/GSM_symbolic.jsonl", limit=1000)
    print(f"Loaded {len(questions)} source questions")

    batch_id = create_noop_batch(questions, limit=1000)
    noop_data = poll_and_collect(batch_id, questions)
    save_noop_data(noop_data, f"{DATA_DIR}/GSM_noop_generated.jsonl")
