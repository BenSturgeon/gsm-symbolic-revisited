#!/usr/bin/env python3
"""
GSM-Symbolic Evaluation Runner

Evaluates frontier models (Claude, GPT, Gemini) on the GSM-Symbolic benchmark.
Uses Anthropic Batch API for Claude models, OpenAI Batch API for GPT, OpenRouter for Gemini.

Usage:
    # Test run (20 questions per model)
    python run_eval.py --limit 20

    # Full run (all 5000 questions)
    python run_eval.py

    # Specific dataset
    python run_eval.py --dataset gsm_p1 --limit 100

    # Specific models only
    python run_eval.py --models claude-opus-4-6 openai/gpt-5.4-20260305
"""

import argparse
import json
import sys
import os
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import ANTHROPIC_MODELS, OPENROUTER_MODELS, ALL_MODELS, DATA_DIR, RESULTS_DIR
from openai_batch import OPENAI_MODELS
from eval_utils import load_questions, compute_accuracy, compute_per_instance_accuracy, load_results


DATA_FILES = {
    "gsm_symbolic": "GSM_symbolic.jsonl",
    "gsm_p1": "GSM_p1.jsonl",
    "gsm_p2": "GSM_p2.jsonl",
}


def run_all(dataset: str, limit: int | None, models: list[str] | None, poll_interval: int):
    """Run evaluation for all specified models."""
    questions = load_questions(f"{DATA_DIR}/{DATA_FILES[dataset]}", limit=limit)
    print(f"Loaded {len(questions)} questions from {dataset}")
    print(f"Models: {len(models or ALL_MODELS)} total\n")

    target_models = models or list(ALL_MODELS.keys())
    all_results = {}

    # --- Anthropic models (batch API) ---
    anthropic_targets = [m for m in target_models if m in ANTHROPIC_MODELS]
    if anthropic_targets:
        from anthropic_batch import run_anthropic_eval
        # Submit all batches first, then poll them
        print("=" * 60)
        print("Submitting Anthropic batches...")
        print("=" * 60)
        for model_id in anthropic_targets:
            results = run_anthropic_eval(model_id, questions, dataset, poll_interval)
            all_results[model_id] = results

    # --- OpenAI models (batch API) ---
    openai_targets = [m for m in target_models if m in OPENAI_MODELS]
    if openai_targets:
        from openai_batch import run_openai_eval
        print("=" * 60)
        print("Submitting OpenAI batches...")
        print("=" * 60)
        for model_id in openai_targets:
            results = run_openai_eval(model_id, questions, dataset_name=dataset, poll_interval=poll_interval)
            all_results[model_id] = results

    # --- OpenRouter models (sequential, Gemini only) ---
    openrouter_targets = [m for m in target_models if m in OPENROUTER_MODELS]
    if openrouter_targets:
        from openrouter_client import run_openrouter_eval
        for model_id in openrouter_targets:
            results = run_openrouter_eval(model_id, questions, dataset)
            all_results[model_id] = results

    # --- Print summary ---
    print("\n" + "=" * 80)
    print(f"RESULTS SUMMARY: {dataset} ({len(questions)} questions)")
    print("=" * 80)
    print(f"{'Model':<35} {'Accuracy':>10} {'Correct':>10} {'Total':>8} {'Fail Extract':>14}")
    print("-" * 80)

    for model_id, results in all_results.items():
        display = ALL_MODELS.get(model_id, model_id)
        stats = compute_accuracy(results)
        print(
            f"{display:<35} {stats['accuracy']*100:>9.1f}% "
            f"{stats['correct']:>10} {stats['total']:>8} "
            f"{stats['failed_extractions']:>14}"
        )

    # Save summary
    summary_path = f"{RESULTS_DIR}/{dataset}/summary.json"
    Path(summary_path).parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    for model_id, results in all_results.items():
        stats = compute_accuracy(results)
        stats["model_id"] = model_id
        stats["display_name"] = ALL_MODELS.get(model_id, model_id)
        summary[model_id] = stats

        # Per-instance distribution (if enough data)
        if len(results) > 100:
            instance_stats = compute_per_instance_accuracy(results)
            accuracies = [s["accuracy"] for s in instance_stats]
            if accuracies:
                import statistics
                stats["mean_instance_accuracy"] = statistics.mean(accuracies)
                stats["std_instance_accuracy"] = statistics.stdev(accuracies) if len(accuracies) > 1 else 0
                stats["min_instance_accuracy"] = min(accuracies)
                stats["max_instance_accuracy"] = max(accuracies)

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="GSM-Symbolic Evaluation Runner")
    parser.add_argument("--dataset", default="gsm_symbolic", choices=DATA_FILES.keys())
    parser.add_argument("--limit", type=int, default=None, help="Limit number of questions (default: all)")
    parser.add_argument("--models", nargs="*", help="Specific model IDs to run")
    parser.add_argument("--poll-interval", type=int, default=30, help="Batch poll interval in seconds")
    args = parser.parse_args()

    # Check API keys
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Warning: ANTHROPIC_API_KEY not set. Anthropic models will be skipped.")
    if not os.environ.get("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set. OpenAI models will be skipped.")
    if not os.environ.get("OPENROUTER_API_KEY"):
        print("Warning: OPENROUTER_API_KEY not set. OpenRouter models will be skipped.")

    run_all(args.dataset, args.limit, args.models, args.poll_interval)


if __name__ == "__main__":
    main()
