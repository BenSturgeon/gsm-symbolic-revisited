"""
OpenAI Batch API client for GSM-Symbolic evaluation.

Uses the OpenAI Batch API for 50% cost reduction on GPT models.
"""

import json
import time
import os
import tempfile
from pathlib import Path

import load_env  # noqa: F401 -- loads API keys from .env
from openai import OpenAI

from config import (
    SYSTEM_PROMPT,
    EIGHT_SHOTS,
    TEMPERATURE,
    TOP_P,
    MAX_TOKENS,
    STOP_SEQUENCES,
    RESULTS_DIR,
)
from eval_utils import Question, evaluate_response, save_results


OPENAI_MODELS = {
    "gpt-5.4": "GPT 5.4",
}


def build_messages(target_question: str) -> list[dict]:
    """Build OpenAI chat messages."""
    lines = []
    for shot in EIGHT_SHOTS:
        lines.append(f"Q: {shot['question']}")
        lines.append(f"A: Let's think step by step. {shot['answer']}. The final answer is {shot['final_answer']}.")
        lines.append("")
    lines.append(f"Q: {target_question}")
    lines.append("A: Let's think step by step.")

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(lines)},
    ]


def create_batch(
    client: OpenAI,
    model_id: str,
    questions: list[Question],
    dataset_name: str = "gsm_symbolic",
) -> str:
    """Create and submit an OpenAI batch. Returns batch ID."""
    # Build input for Responses API (required for reasoning models like GPT-5.4)
    messages = build_messages(target_question="")  # just to check format

    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        for q in questions:
            # Use Responses API format
            prompt_lines = []
            for shot in EIGHT_SHOTS:
                prompt_lines.append(f"Q: {shot['question']}")
                prompt_lines.append(f"A: Let's think step by step. {shot['answer']}. The final answer is {shot['final_answer']}.")
                prompt_lines.append("")
            prompt_lines.append(f"Q: {q.question}")
            prompt_lines.append("A: Let's think step by step.")

            request = {
                "custom_id": f"{dataset_name}_{q.id}_{q.instance}",
                "method": "POST",
                "url": "/v1/responses",
                "body": {
                    "model": model_id,
                    "instructions": SYSTEM_PROMPT,
                    "input": "\n".join(prompt_lines),
                    "reasoning": {"effort": "low"},
                    "max_output_tokens": MAX_TOKENS,
                    "temperature": TEMPERATURE,
                    "top_p": TOP_P,
                },
            }
            f.write(json.dumps(request) + "\n")
        batch_file_path = f.name

    # Upload file
    with open(batch_file_path, "rb") as f:
        file_obj = client.files.create(file=f, purpose="batch")

    # Create batch
    batch = client.batches.create(
        input_file_id=file_obj.id,
        endpoint="/v1/responses",
        completion_window="24h",
    )

    os.unlink(batch_file_path)
    print(f"  Batch created: {batch.id} ({len(questions)} requests)")
    return batch.id


def poll_batch(client: OpenAI, batch_id: str, poll_interval: int = 30) -> None:
    """Poll until batch completes."""
    while True:
        batch = client.batches.retrieve(batch_id)
        completed = batch.request_counts.completed if batch.request_counts else 0
        failed = batch.request_counts.failed if batch.request_counts else 0
        total = batch.request_counts.total if batch.request_counts else 0
        print(
            f"  Batch {batch_id}: {batch.status} "
            f"(completed={completed}, failed={failed}, total={total})"
        )
        if batch.status in ("completed", "failed", "expired", "cancelled"):
            if batch.status != "completed":
                print(f"  WARNING: Batch ended with status {batch.status}")
                if batch.errors:
                    for err in batch.errors.data[:5]:
                        print(f"    Error: {err.message}")
            return
        time.sleep(poll_interval)


def collect_results(
    client: OpenAI,
    batch_id: str,
    model_id: str,
    questions: list[Question],
    dataset_name: str = "gsm_symbolic",
) -> list:
    """Collect results from a completed batch."""
    batch = client.batches.retrieve(batch_id)
    if not batch.output_file_id:
        print(f"  No output file for batch {batch_id}")
        return []

    # Download results
    content = client.files.content(batch.output_file_id).text

    # Build lookup
    q_lookup = {}
    for q in questions:
        key = f"{dataset_name}_{q.id}_{q.instance}"
        q_lookup[key] = q

    eval_results = []
    for line in content.strip().split("\n"):
        if not line.strip():
            continue
        result = json.loads(line)
        custom_id = result["custom_id"]
        q = q_lookup.get(custom_id)
        if q is None:
            continue

        if result.get("error"):
            response_text = f"[ERROR: {result['error']}]"
        else:
            body = result["response"]["body"]
            # Handle both Chat Completions and Responses API formats
            if "choices" in body:
                response_text = body["choices"][0]["message"]["content"]
            elif "output" in body:
                # Responses API: output is a list of content blocks
                output_texts = []
                for block in body["output"]:
                    if block.get("type") == "message":
                        for content in block.get("content", []):
                            if content.get("type") == "output_text":
                                output_texts.append(content["text"])
                    elif block.get("type") == "output_text":
                        output_texts.append(block.get("text", ""))
                response_text = "\n".join(output_texts) if output_texts else "[ERROR: no output text found]"
            else:
                response_text = f"[ERROR: unexpected response format]"

        eval_result = evaluate_response(q, model_id, response_text)
        eval_results.append(eval_result)

    return eval_results


def run_openai_eval(
    model_id: str,
    questions: list[Question],
    dataset_name: str = "gsm_symbolic",
    poll_interval: int = 30,
) -> list:
    """Full pipeline: submit batch, poll, collect, save."""
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    display_name = OPENAI_MODELS.get(model_id, model_id)
    print(f"\n{'='*60}")
    print(f"Running {display_name} ({model_id}) on {len(questions)} questions")
    print(f"{'='*60}")

    batch_id = create_batch(client, model_id, questions, dataset_name)
    poll_batch(client, batch_id, poll_interval)
    results = collect_results(client, batch_id, model_id, questions, dataset_name)

    safe_name = model_id.replace("/", "_").replace("-", "_")
    out_path = f"{RESULTS_DIR}/{dataset_name}/{safe_name}.jsonl"
    save_results(results, out_path)
    print(f"  Saved {len(results)} results to {out_path}")

    return results


if __name__ == "__main__":
    import sys
    from eval_utils import load_questions
    from config import DATA_DIR

    dataset = sys.argv[1] if len(sys.argv) > 1 else "gsm_symbolic"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 20

    data_files = {
        "gsm_symbolic": "GSM_symbolic.jsonl",
        "gsm_p1": "GSM_p1.jsonl",
        "gsm_p2": "GSM_p2.jsonl",
    }

    questions = load_questions(f"{DATA_DIR}/{data_files[dataset]}", limit=limit)
    print(f"Loaded {len(questions)} questions from {dataset}")

    for model_id in OPENAI_MODELS:
        run_openai_eval(model_id, questions, dataset)
