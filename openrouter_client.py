"""
OpenRouter client for GSM-Symbolic evaluation.

Handles GPT 5.4, Gemini 3.1 Pro, and Gemini 3.1 Flash Lite.
Uses sequential requests (OpenRouter doesn't have a batch API with 50% discount).
Includes retry logic and rate limiting.
"""

import json
import os
import time
from pathlib import Path

import load_env  # noqa: F401 -- loads API keys from .env
import requests

from config import (
    OPENROUTER_MODELS,
    SYSTEM_PROMPT,
    EIGHT_SHOTS,
    TEMPERATURE,
    TOP_P,
    MAX_TOKENS,
    STOP_SEQUENCES,
    RESULTS_DIR,
)
from eval_utils import Question, evaluate_response, save_results


OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


def build_messages(target_question: str) -> list[dict]:
    """Build OpenAI-compatible messages for OpenRouter."""
    # System message
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Build the 8-shot + target as a single user message (completion-style)
    lines = []
    for shot in EIGHT_SHOTS:
        lines.append(f"Q: {shot['question']}")
        lines.append(f"A: Let's think step by step. {shot['answer']}. The final answer is {shot['final_answer']}.")
        lines.append("")
    lines.append(f"Q: {target_question}")
    lines.append("A: Let's think step by step.")

    messages.append({"role": "user", "content": "\n".join(lines)})
    return messages


def call_openrouter(
    model_id: str,
    question: Question,
    api_key: str,
    max_retries: int = 3,
) -> str:
    """Call OpenRouter API for a single question. Returns response text."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/gsm-symbolic-eval",
        "X-Title": "GSM-Symbolic Evaluation",
    }

    payload = {
        "model": model_id,
        "messages": build_messages(question.question),
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "stop": STOP_SEQUENCES,
    }

    for attempt in range(max_retries):
        try:
            resp = requests.post(
                OPENROUTER_API_URL,
                headers=headers,
                json=payload,
                timeout=120,
            )

            if resp.status_code == 429:
                wait = min(2 ** attempt * 5, 60)
                print(f"    Rate limited, waiting {wait}s...")
                time.sleep(wait)
                continue

            resp.raise_for_status()
            data = resp.json()

            if "choices" in data and len(data["choices"]) > 0:
                return data["choices"][0]["message"]["content"]
            else:
                print(f"    Unexpected response format: {json.dumps(data)[:200]}")
                return "[ERROR: unexpected response format]"

        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                wait = 2 ** attempt * 2
                print(f"    Request error: {e}, retrying in {wait}s...")
                time.sleep(wait)
            else:
                return f"[ERROR: {e}]"

    return "[ERROR: max retries exceeded]"


def run_openrouter_eval(
    model_id: str,
    questions: list[Question],
    dataset_name: str = "gsm_symbolic",
    requests_per_second: float = 5.0,
) -> list:
    """Run evaluation for a single OpenRouter model."""
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY environment variable not set")

    display_name = OPENROUTER_MODELS.get(model_id, model_id)
    print(f"\n{'='*60}")
    print(f"Running {display_name} ({model_id}) on {len(questions)} questions")
    print(f"{'='*60}")

    eval_results = []
    min_interval = 1.0 / requests_per_second

    for i, q in enumerate(questions):
        start = time.time()

        response_text = call_openrouter(model_id, q, api_key)
        result = evaluate_response(q, model_id, response_text)
        eval_results.append(result)

        status = "correct" if result.correct else "wrong"
        if i % 10 == 0 or i == len(questions) - 1:
            running_acc = sum(1 for r in eval_results if r.correct) / len(eval_results) * 100
            print(f"  [{i+1}/{len(questions)}] {status} (running acc: {running_acc:.1f}%)")

        # Rate limiting
        elapsed = time.time() - start
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)

    # Save
    safe_name = model_id.replace("/", "_").replace("-", "_")
    out_path = f"{RESULTS_DIR}/{dataset_name}/{safe_name}.jsonl"
    save_results(eval_results, out_path)
    print(f"  Saved {len(eval_results)} results to {out_path}")

    return eval_results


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

    for model_id in OPENROUTER_MODELS:
        run_openrouter_eval(model_id, questions, dataset)
