#!/usr/bin/env python3
"""
Parallel GSM-Symbolic evaluation.

Submits ALL batch API requests first (Anthropic + OpenAI), then runs OpenRouter
concurrently while batches process. Polls all batches together.

Usage:
    python run_parallel.py --limit 20   # test run
    python run_parallel.py              # full run
"""

import argparse
import json
import os
import sys
import time
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import ANTHROPIC_MODELS, OPENROUTER_MODELS, ALL_MODELS, DATA_DIR, RESULTS_DIR
from openai_batch import OPENAI_MODELS
from eval_utils import load_questions, compute_accuracy, save_results

DATA_FILES = {
    "gsm_symbolic": "GSM_symbolic.jsonl",
    "gsm_p1": "GSM_p1.jsonl",
    "gsm_p2": "GSM_p2.jsonl",
}


def run_parallel(dataset: str, limit: int | None):
    questions = load_questions(f"{DATA_DIR}/{DATA_FILES[dataset]}", limit=limit)
    print(f"Loaded {len(questions)} questions from {dataset}")

    all_results = {}
    lock = threading.Lock()

    # ---- Phase 1: Submit all batches (non-blocking) ----

    # Anthropic batches
    anthropic_batches = {}  # model_id -> batch_id
    anthropic_client = None
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        from anthropic_batch import create_batch, build_messages
        anthropic_client = anthropic.Anthropic()
        print("\n--- Submitting Anthropic batches ---")
        for model_id in ANTHROPIC_MODELS:
            batch_id = create_batch(anthropic_client, model_id, questions, dataset)
            anthropic_batches[model_id] = batch_id

    # OpenAI batches
    openai_batches = {}  # model_id -> batch_id
    openai_client = None
    if os.environ.get("OPENAI_API_KEY"):
        from openai import OpenAI
        from openai_batch import create_batch as oai_create_batch
        openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
        print("\n--- Submitting OpenAI batches ---")
        for model_id in OPENAI_MODELS:
            batch_id = oai_create_batch(openai_client, model_id, questions, dataset)
            openai_batches[model_id] = batch_id

    # ---- Phase 2: Run OpenRouter models in threads while batches process ----
    def run_openrouter_model(model_id):
        from openrouter_client import run_openrouter_eval
        results = run_openrouter_eval(model_id, questions, dataset)
        with lock:
            all_results[model_id] = results

    openrouter_threads = []
    if os.environ.get("OPENROUTER_API_KEY"):
        for model_id in OPENROUTER_MODELS:
            t = threading.Thread(target=run_openrouter_model, args=(model_id,))
            t.start()
            openrouter_threads.append(t)

    # ---- Phase 3: Poll all batches until done ----
    print("\n--- Polling batches ---")

    # Poll Anthropic
    if anthropic_client and anthropic_batches:
        from anthropic_batch import collect_results as ant_collect
        pending = dict(anthropic_batches)
        while pending:
            time.sleep(15)
            for model_id, batch_id in list(pending.items()):
                batch = anthropic_client.messages.batches.retrieve(batch_id)
                counts = batch.request_counts
                print(f"  [{ANTHROPIC_MODELS[model_id]}] {batch.processing_status} "
                      f"(done={counts.succeeded}/{counts.succeeded + counts.processing})")
                if batch.processing_status == "ended":
                    results = ant_collect(anthropic_client, batch_id, model_id, questions, dataset)
                    safe = model_id.replace("-", "_")
                    save_results(results, f"{RESULTS_DIR}/{dataset}/{safe}.jsonl")
                    with lock:
                        all_results[model_id] = results
                    del pending[model_id]

    # Poll OpenAI
    if openai_client and openai_batches:
        from openai_batch import collect_results as oai_collect
        pending = dict(openai_batches)
        while pending:
            time.sleep(15)
            for model_id, batch_id in list(pending.items()):
                batch = openai_client.batches.retrieve(batch_id)
                completed = batch.request_counts.completed if batch.request_counts else 0
                total = batch.request_counts.total if batch.request_counts else 0
                print(f"  [{OPENAI_MODELS[model_id]}] {batch.status} "
                      f"(done={completed}/{total})")
                if batch.status in ("completed", "failed", "expired", "cancelled"):
                    results = oai_collect(openai_client, batch_id, model_id, questions, dataset)
                    safe = model_id.replace("-", "_")
                    save_results(results, f"{RESULTS_DIR}/{dataset}/{safe}.jsonl")
                    with lock:
                        all_results[model_id] = results
                    del pending[model_id]

    # Wait for OpenRouter threads
    for t in openrouter_threads:
        t.join()

    # ---- Print summary ----
    print("\n" + "=" * 80)
    print(f"RESULTS SUMMARY: {dataset} ({len(questions)} questions)")
    print("=" * 80)
    print(f"{'Model':<35} {'Accuracy':>10} {'Correct':>10} {'Total':>8}")
    print("-" * 80)

    for model_id in list(ANTHROPIC_MODELS) + list(OPENAI_MODELS) + list(OPENROUTER_MODELS):
        if model_id not in all_results:
            continue
        display = ALL_MODELS.get(model_id, model_id)
        stats = compute_accuracy(all_results[model_id])
        print(f"{display:<35} {stats['accuracy']*100:>9.1f}% {stats['correct']:>10} {stats['total']:>8}")

    # Save summary
    summary_path = f"{RESULTS_DIR}/{dataset}/summary.json"
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    for model_id, results in all_results.items():
        stats = compute_accuracy(results)
        stats["model_id"] = model_id
        stats["display_name"] = ALL_MODELS.get(model_id, model_id)
        summary[model_id] = stats
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="gsm_symbolic", choices=DATA_FILES.keys())
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    run_parallel(args.dataset, args.limit)


if __name__ == "__main__":
    main()
