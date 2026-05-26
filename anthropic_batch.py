"""
Anthropic Message Batches API client for GSM-Symbolic evaluation.

Uses the batch API for 50% cost reduction on all Claude models.
Batches are processed asynchronously -- submit, poll, collect results.
"""

import json
import time
import os
from pathlib import Path

import load_env  # noqa: F401 -- loads API keys from .env
import anthropic

from config import (
    ANTHROPIC_MODELS,
    SYSTEM_PROMPT,
    EIGHT_SHOTS,
    TEMPERATURE,
    MAX_TOKENS,
    STOP_SEQUENCES,
    RESULTS_DIR,
)
from eval_utils import Question, load_questions, evaluate_response, save_results


def build_messages(target_question: str) -> list[dict]:
    """Build the messages array for the Anthropic API (8-shot CoT)."""
    # We use a single user message with the full prompt to match the paper's
    # completion-style format. The system prompt goes in the system field.
    lines = []
    for shot in EIGHT_SHOTS:
        lines.append(f"Q: {shot['question']}")
        lines.append(f"A: Let's think step by step. {shot['answer']}. The final answer is {shot['final_answer']}.")
        lines.append("")
    lines.append(f"Q: {target_question}")
    lines.append("A: Let's think step by step.")

    return [{"role": "user", "content": "\n".join(lines)}]


def create_batch(
    client: anthropic.Anthropic,
    model_id: str,
    questions: list[Question],
    dataset_name: str = "gsm_symbolic",
) -> str:
    """Submit a batch of questions to the Anthropic Batch API. Returns batch ID."""
    requests = []
    for q in questions:
        requests.append({
            "custom_id": f"{dataset_name}_{q.id}_{q.instance}",
            "params": {
                "model": model_id,
                "max_tokens": MAX_TOKENS,
                "temperature": TEMPERATURE,
                "system": SYSTEM_PROMPT,
                "messages": build_messages(q.question),
                "stop_sequences": STOP_SEQUENCES,
            },
        })

    batch = client.messages.batches.create(requests=requests)
    print(f"  Batch created: {batch.id} ({len(requests)} requests)")
    return batch.id


def poll_batch(client: anthropic.Anthropic, batch_id: str, poll_interval: int = 30) -> None:
    """Poll until batch completes."""
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        counts = batch.request_counts
        total = counts.processing + counts.succeeded + counts.errored + counts.canceled + counts.expired
        print(
            f"  Batch {batch_id}: {batch.processing_status} "
            f"(succeeded={counts.succeeded}, processing={counts.processing}, "
            f"errored={counts.errored}, total={total})"
        )
        if batch.processing_status == "ended":
            return
        time.sleep(poll_interval)


def collect_results(
    client: anthropic.Anthropic,
    batch_id: str,
    model_id: str,
    questions: list[Question],
    dataset_name: str = "gsm_symbolic",
) -> list:
    """Collect results from a completed batch."""
    # Build lookup from custom_id -> question
    q_lookup = {}
    for q in questions:
        key = f"{dataset_name}_{q.id}_{q.instance}"
        q_lookup[key] = q

    eval_results = []
    for result in client.messages.batches.results(batch_id):
        custom_id = result.custom_id
        q = q_lookup.get(custom_id)
        if q is None:
            print(f"  Warning: unknown custom_id {custom_id}")
            continue

        if result.result.type == "succeeded":
            response_text = result.result.message.content[0].text
        else:
            response_text = f"[ERROR: {result.result.type}]"

        eval_result = evaluate_response(q, model_id, response_text)
        eval_results.append(eval_result)

    return eval_results


def run_anthropic_eval(
    model_id: str,
    questions: list[Question],
    dataset_name: str = "gsm_symbolic",
    poll_interval: int = 30,
) -> list:
    """Full pipeline: submit batch, poll, collect, save."""
    client = anthropic.Anthropic()  # uses ANTHROPIC_API_KEY env var
    display_name = ANTHROPIC_MODELS.get(model_id, model_id)
    print(f"\n{'='*60}")
    print(f"Running {display_name} ({model_id}) on {len(questions)} questions")
    print(f"{'='*60}")

    batch_id = create_batch(client, model_id, questions, dataset_name)
    poll_batch(client, batch_id, poll_interval)
    results = collect_results(client, batch_id, model_id, questions, dataset_name)

    # Save
    safe_name = model_id.replace("/", "_").replace("-", "_")
    out_path = f"{RESULTS_DIR}/{dataset_name}/{safe_name}.jsonl"
    save_results(results, out_path)
    print(f"  Saved {len(results)} results to {out_path}")

    return results


if __name__ == "__main__":
    import sys

    dataset = sys.argv[1] if len(sys.argv) > 1 else "gsm_symbolic"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 20

    data_files = {
        "gsm_symbolic": "GSM_symbolic.jsonl",
        "gsm_p1": "GSM_p1.jsonl",
        "gsm_p2": "GSM_p2.jsonl",
    }

    from config import DATA_DIR
    questions = load_questions(f"{DATA_DIR}/{data_files[dataset]}", limit=limit)
    print(f"Loaded {len(questions)} questions from {dataset}")

    for model_id in ANTHROPIC_MODELS:
        run_anthropic_eval(model_id, questions, dataset)
