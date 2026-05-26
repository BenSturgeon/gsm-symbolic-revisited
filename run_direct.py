#!/usr/bin/env python3
"""
Direct (non-batch) evaluation runner. Faster for moderate question counts.
Runs a single model on a dataset with synchronous API calls.

Usage:
    python run_direct.py <model_id> <dataset> <limit>
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))

import anthropic
import requests as req

from config import SYSTEM_PROMPT, EIGHT_SHOTS, MAX_TOKENS, STOP_SEQUENCES, RESULTS_DIR, ANTHROPIC_MODELS
from eval_utils import load_questions, extract_final_answer, evaluate_response, save_results, compute_accuracy

DATA_FILES = {
    "gsm_symbolic": "data/generated_data/GSM_symbolic.jsonl",
    "gsm_p1": "data/generated_data/GSM_p1.jsonl",
    "gsm_p2": "data/generated_data/GSM_p2.jsonl",
    "gsm_noop": "data/generated_data/GSM_noop_generated.jsonl",
}


def build_prompt_text():
    """Build the 8-shot prefix (reused for all questions)."""
    lines = []
    for shot in EIGHT_SHOTS:
        lines.append(f"Q: {shot['question']}")
        lines.append(f"A: Let's think step by step. {shot['answer']}. The final answer is {shot['final_answer']}.")
        lines.append("")
    return "\n".join(lines)


PROMPT_PREFIX = build_prompt_text()


def call_anthropic(client, model_id, question_text):
    prompt = PROMPT_PREFIX + f"Q: {question_text}\nA: Let's think step by step."
    resp = client.messages.create(
        model=model_id,
        max_tokens=MAX_TOKENS,
        temperature=0.0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        stop_sequences=STOP_SEQUENCES,
    )
    return resp.content[0].text


def call_openrouter(api_key, model_id, question_text):
    prompt = PROMPT_PREFIX + f"Q: {question_text}\nA: Let's think step by step."
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.0,
        "max_tokens": MAX_TOKENS,
        "stop": STOP_SEQUENCES,
    }
    for attempt in range(3):
        try:
            resp = req.post("https://openrouter.ai/api/v1/chat/completions",
                           headers=headers, json=payload, timeout=120)
            if resp.status_code == 429:
                time.sleep(2 ** attempt * 5)
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt == 2:
                return f"[ERROR: {e}]"
            time.sleep(2 ** attempt * 2)
    return "[ERROR: max retries]"


def run(model_id, dataset, limit):
    questions = load_questions(DATA_FILES[dataset], limit=limit)
    print(f"{model_id} | {dataset} | {len(questions)} questions")

    is_anthropic = model_id in ANTHROPIC_MODELS
    client = None
    api_key = None

    if is_anthropic:
        client = anthropic.Anthropic()
    else:
        api_key = os.environ["OPENROUTER_API_KEY"]

    results = []
    for i, q in enumerate(questions):
        if is_anthropic:
            resp = call_anthropic(client, model_id, q.question)
        else:
            resp = call_openrouter(api_key, model_id, q.question)

        result = evaluate_response(q, model_id, resp)
        results.append(result)

        if (i + 1) % 100 == 0 or i == len(questions) - 1:
            acc = sum(1 for r in results if r.correct) / len(results) * 100
            print(f"  [{i+1}/{len(questions)}] running acc: {acc:.1f}%")

    stats = compute_accuracy(results)
    safe = model_id.replace("/", "_").replace("-", "_")
    out_path = f"{RESULTS_DIR}/{dataset}/{safe}.jsonl"
    save_results(results, out_path)
    print(f"DONE: {stats['correct']}/{stats['total']} ({stats['accuracy']*100:.1f}%) -> {out_path}")


if __name__ == "__main__":
    model_id = sys.argv[1]
    dataset = sys.argv[2] if len(sys.argv) > 2 else "gsm_symbolic"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
    run(model_id, dataset, limit)
