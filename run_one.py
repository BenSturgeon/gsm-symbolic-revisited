#!/usr/bin/env python3
"""
Run a single model on a dataset. Auto-detects API type.

Usage:
    python run_one.py <model_id> [dataset] [limit]

Examples:
    python run_one.py claude-haiku-4-5-20251001 gsm_symbolic 1000
    python run_one.py google/gemini-3.1-flash-lite-preview-20260303 gsm_symbolic 1000
    python run_one.py openai/gpt-5.4-20260305 gsm_symbolic 1000
"""

import json
import os
import sys
import time
import re

sys.path.insert(0, os.path.dirname(__file__))

# Load keys
import load_env  # noqa: F401 -- loads API keys from .env (or keys.json fallback)

from config import SYSTEM_PROMPT, EIGHT_SHOTS, MAX_TOKENS, STOP_SEQUENCES, ANTHROPIC_MODELS, RESULTS_DIR

DEEPSEEK_MODELS = {"deepseek-chat": "DeepSeek V3.2"}
OPENAI_DIRECT_MODELS = {"gpt-4o": "GPT-4o", "gpt-5.4": "GPT 5.4"}
from eval_utils import load_questions, evaluate_response, save_results, compute_accuracy

DATA_FILES = {
    "gsm_symbolic": "data/generated_data/GSM_symbolic.jsonl",
    "gsm_p1": "data/generated_data/GSM_p1.jsonl",
    "gsm_p2": "data/generated_data/GSM_p2.jsonl",
    "gsm_noop": "data/generated_data/GSM_noop_generated.jsonl",
    "gsm_noop_filtered": "data/generated_data/GSM_noop_filtered.jsonl",
    "gsm_noop_ambiguous": "data/generated_data/GSM_noop_ambiguous.jsonl",
    "gsm_noop_hard": "data/generated_data/GSM_noop_hard.jsonl",
    "gsm_noop_final": "data/generated_data/GSM_noop_final.jsonl",
    "gsm_noop_handcrafted": "data/generated_data/GSM_noop_handcrafted.jsonl",
    "gsm_noop_final_filtered": "data/generated_data/GSM_noop_final_filtered.jsonl",
    "gsm_symbolic_100": "data/generated_data/GSM_symbolic_100x10.jsonl",
    "gsm_noop_100": "data/generated_data/GSM_noop_100.jsonl",
    "gsm_noop_100_filtered": "data/generated_data/GSM_noop_100_filtered.jsonl",
    "gsm_noop_100_filtered_gpt55": "data/generated_data/GSM_noop_100_filtered_gpt55.jsonl",
}

PROMPT_PREFIX = "\n".join(
    f"Q: {s['question']}\nA: Let's think step by step. {s['answer']}. The final answer is {s['final_answer']}.\n"
    for s in EIGHT_SHOTS
)


def run_anthropic_batch(model_id, questions, dataset):
    """Use Anthropic Batch API."""
    import anthropic
    client = anthropic.Anthropic()

    # Submit
    requests = []
    for q in questions:
        prompt = PROMPT_PREFIX + f"Q: {q.question}\nA: Let's think step by step."
        requests.append({
            "custom_id": f"{dataset}_{q.id}_{q.instance}",
            "params": {
                "model": model_id,
                "max_tokens": MAX_TOKENS,
                "temperature": 0.0,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": prompt}],
                "stop_sequences": STOP_SEQUENCES,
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
    q_lookup = {f"{dataset}_{q.id}_{q.instance}": q for q in questions}
    results = []
    for r in client.messages.batches.results(batch.id):
        q = q_lookup.get(r.custom_id)
        if q is None:
            continue
        text = r.result.message.content[0].text if r.result.type == "succeeded" else "[ERROR]"
        results.append(evaluate_response(q, model_id, text))

    return results


def run_openai_sequential(model_id, questions, dataset):
    """Use OpenAI API directly."""
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    results = []

    for i, q in enumerate(questions):
        prompt = PROMPT_PREFIX + f"Q: {q.question}\nA: Let's think step by step."
        for attempt in range(3):
            try:
                params = {
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                }
                # GPT 5.4+ uses max_completion_tokens and doesn't support stop
                if "5.4" in model_id or "5.5" in model_id:
                    params["max_completion_tokens"] = MAX_TOKENS
                    params["temperature"] = 1  # reasoning models may not support temp=0
                else:
                    params["max_tokens"] = MAX_TOKENS
                    params["temperature"] = 0.0
                    params["stop"] = STOP_SEQUENCES
                resp = client.chat.completions.create(**params)
                text = resp.choices[0].message.content or "[ERROR: null response]"
                break
            except Exception as e:
                if attempt == 2:
                    text = f"[ERROR: {e}]"
                time.sleep(2 ** attempt * 2)

        results.append(evaluate_response(q, model_id, text))
        if (i + 1) % 50 == 0:
            acc = sum(1 for r in results if r.correct) / len(results) * 100
            print(f"  [{i+1}/{len(questions)}] acc: {acc:.1f}%", flush=True)
            safe = model_id.replace("/", "_").replace("-", "_")
            out_path = f"{RESULTS_DIR}/{dataset}/{safe}.jsonl"
            save_results(results, out_path)

    return results


def run_deepseek_sequential(model_id, questions, dataset):
    """Use DeepSeek direct API."""
    import requests as req
    api_key = os.environ["DEEPSEEK_API_KEY"]
    results = []

    for i, q in enumerate(questions):
        prompt = PROMPT_PREFIX + f"Q: {q.question}\nA: Let's think step by step."
        for attempt in range(3):
            try:
                resp = req.post(
                    "https://api.deepseek.com/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.0,
                        "max_tokens": MAX_TOKENS,
                        "stop": STOP_SEQUENCES,
                    },
                    timeout=120,
                )
                if resp.status_code == 429:
                    time.sleep(2 ** attempt * 5)
                    continue
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                text = content if content is not None else "[ERROR: null response]"
                break
            except Exception as e:
                if attempt == 2:
                    text = f"[ERROR: {e}]"
                time.sleep(2 ** attempt * 2)

        results.append(evaluate_response(q, model_id, text))
        if (i + 1) % 50 == 0:
            acc = sum(1 for r in results if r.correct) / len(results) * 100
            print(f"  [{i+1}/{len(questions)}] acc: {acc:.1f}%", flush=True)
            # Incremental save
            safe = model_id.replace("/", "_").replace("-", "_")
            out_path = f"{RESULTS_DIR}/{dataset}/{safe}.jsonl"
            save_results(results, out_path)

    return results


def run_openrouter_sequential(model_id, questions, dataset):
    """Use OpenRouter sequential calls."""
    import requests as req
    api_key = os.environ["OPENROUTER_API_KEY"]
    results = []

    for i, q in enumerate(questions):
        prompt = PROMPT_PREFIX + f"Q: {q.question}\nA: Let's think step by step."
        for attempt in range(3):
            try:
                resp = req.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    json={
                        "model": model_id,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.0,
                        "max_tokens": MAX_TOKENS,
                        "stop": STOP_SEQUENCES,
                    },
                    timeout=120,
                )
                if resp.status_code == 429:
                    time.sleep(2 ** attempt * 5)
                    continue
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"]
                text = content if content is not None else "[ERROR: null response]"
                break
            except Exception as e:
                if attempt == 2:
                    text = f"[ERROR: {e}]"
                time.sleep(2 ** attempt * 2)

        results.append(evaluate_response(q, model_id, text))
        if (i + 1) % 50 == 0:
            acc = sum(1 for r in results if r.correct) / len(results) * 100
            print(f"  [{i+1}/{len(questions)}] acc: {acc:.1f}%", flush=True)
            # Incremental save
            safe = model_id.replace("/", "_").replace("-", "_")
            out_path = f"{RESULTS_DIR}/{dataset}/{safe}.jsonl"
            save_results(results, out_path)

    return results


def main():
    model_id = sys.argv[1]
    dataset = sys.argv[2] if len(sys.argv) > 2 else "gsm_symbolic"
    limit = int(sys.argv[3]) if len(sys.argv) > 3 else 1000

    questions = load_questions(DATA_FILES[dataset], limit=limit)
    print(f"{model_id} | {dataset} | {len(questions)} questions", flush=True)

    if model_id in ANTHROPIC_MODELS:
        results = run_anthropic_batch(model_id, questions, dataset)
    elif model_id in DEEPSEEK_MODELS:
        results = run_deepseek_sequential(model_id, questions, dataset)
    elif model_id in OPENAI_DIRECT_MODELS:
        results = run_openai_sequential(model_id, questions, dataset)
    else:
        results = run_openrouter_sequential(model_id, questions, dataset)

    stats = compute_accuracy(results)
    safe = model_id.replace("/", "_").replace("-", "_")
    out_path = f"{RESULTS_DIR}/{dataset}/{safe}.jsonl"
    save_results(results, out_path)
    print(f"FINAL: {stats['correct']}/{stats['total']} ({stats['accuracy']*100:.1f}%) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
