#!/usr/bin/env python3
"""Check status of all running eval jobs and print a summary table."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

JOBS = {
    # GSM-Symbolic 1K
    "bskqn48k8": ("Haiku 4.5", "gsm_symbolic", "Anthropic Batch"),
    "b38pwindh": ("Sonnet 4.6", "gsm_symbolic", "Anthropic Batch"),
    "balkwjte4": ("Sonnet 4.5", "gsm_symbolic", "Anthropic Batch"),
    "bzd7fv00j": ("Opus 4.5", "gsm_symbolic", "Anthropic Batch"),
    "b95oskwaz": ("Opus 4.6", "gsm_symbolic", "Anthropic Batch"),
    "bye1fsvs4": ("GPT 5.4", "gsm_symbolic", "OpenRouter seq"),
    "bfvarpxun": ("Gemini 3.1 Pro", "gsm_symbolic", "OpenRouter seq"),
    "bfg504e26": ("Gemini Flash Lite", "gsm_symbolic", "OpenRouter seq"),
    "bagqwvssd": ("DeepSeek V3.2", "gsm_symbolic", "DeepSeek API"),
    "bmk1ei1kj": ("Qwen 3.6 Plus", "gsm_symbolic", "OpenRouter seq"),
    "bbso1z7tx": ("GLM 5.1", "gsm_symbolic", "OpenRouter seq"),
    # NoOp 1K
    "bfqdpb9gj": ("Haiku 4.5", "gsm_noop", "Anthropic Batch"),
    "bm4vjvtfn": ("Sonnet 4.6", "gsm_noop", "Anthropic Batch"),
    "b3vl4odbt": ("Sonnet 4.5", "gsm_noop", "Anthropic Batch"),
    "bs1rk4kqt": ("Opus 4.5", "gsm_noop", "Anthropic Batch"),
    "btn4f7q7n": ("Opus 4.6", "gsm_noop", "Anthropic Batch"),
    "bjjif7rhd": ("DeepSeek V3.2", "gsm_noop", "DeepSeek API"),
    "b9d1d5ml7": ("Qwen 3.6 Plus", "gsm_noop", "OpenRouter seq"),
    "b5ls93qxf": ("GLM 5.1", "gsm_noop", "OpenRouter seq"),
    "bj8ei84ez": ("GPT 5.4", "gsm_noop", "OpenRouter seq"),
    "bgh818i8t": ("Gemini Flash Lite", "gsm_noop", "OpenRouter seq"),
}

TASK_DIR = "/tmp/claude-1000/-workspace/545abc36-0ad9-4ee3-9831-eeae0047b791/tasks"
RESULTS_DIR = "/workspace/gsm_symbolic_eval/results"

MODEL_FILE_MAP = {
    "Haiku 4.5": "claude_haiku_4_5_20251001",
    "Sonnet 4.6": "claude_sonnet_4_6",
    "Sonnet 4.5": "claude_sonnet_4_5_20250929",
    "Opus 4.5": "claude_opus_4_5_20251101",
    "Opus 4.6": "claude_opus_4_6",
    "GPT 5.4": "openai_gpt_5.4_20260305",
    "Gemini 3.1 Pro": "google_gemini_3.1_pro_preview_20260219",
    "Gemini Flash Lite": "google_gemini_3.1_flash_lite_preview_20260303",
    "DeepSeek V3.2": "deepseek_chat",
    "Qwen 3.6 Plus": "qwen_qwen3.6_plus",
    "GLM 5.1": "z_ai_glm_5.1",
}


def get_job_status(job_id):
    """Check if a background job has finished and parse its output."""
    output_file = f"{TASK_DIR}/{job_id}.output"
    if not os.path.exists(output_file):
        return "unknown", None

    with open(output_file) as f:
        content = f.read()

    if not content.strip():
        return "running (no output yet)", None

    if "FINAL:" in content:
        # Extract accuracy from FINAL line
        for line in content.strip().split("\n"):
            if "FINAL:" in line:
                return "done", line.strip()
        return "done", None

    # Still running -- grab last line
    lines = [l for l in content.strip().split("\n") if l.strip()]
    last = lines[-1] if lines else ""
    return "running", last


def check_result_files(dataset):
    """Check result files for completed evaluations."""
    results = {}
    result_dir = f"{RESULTS_DIR}/{dataset}"
    if not os.path.exists(result_dir):
        return results
    for fname in os.listdir(result_dir):
        if not fname.endswith(".jsonl"):
            continue
        path = f"{result_dir}/{fname}"
        with open(path) as f:
            lines = [json.loads(l) for l in f if l.strip()]
        if not lines:
            continue
        correct = sum(1 for l in lines if l.get("correct"))
        total = len(lines)
        results[fname.replace(".jsonl", "")] = (correct, total)
    return results


def main():
    print("=" * 90)
    print("GSM-SYMBOLIC EVALUATION STATUS")
    print("=" * 90)

    for dataset in ["gsm_symbolic", "gsm_noop"]:
        print(f"\n--- {dataset.upper()} ---")
        print(f"{'Model':<22} {'API':<18} {'Job Status':<25} {'Result':>15}")
        print("-" * 90)

        result_files = check_result_files(dataset)

        for job_id, (model, ds, api) in JOBS.items():
            if ds != dataset:
                continue
            status, detail = get_job_status(job_id)

            # Check result file
            file_key = MODEL_FILE_MAP.get(model, "")
            result_str = ""
            if file_key in result_files:
                c, t = result_files[file_key]
                if t >= 100:  # only show 1K results, not old 20-question ones
                    result_str = f"{c}/{t} ({c/t*100:.1f}%)"

            if not result_str and "FINAL:" in (detail or ""):
                result_str = detail.split("FINAL:")[-1].strip().split("->")[0].strip()

            status_str = status
            if status == "running" and detail:
                status_str = f"running: {detail[:40]}"

            print(f"{model:<22} {api:<18} {status_str:<25} {result_str:>15}")

        # Show queued OpenRouter NoOp jobs
        if dataset == "gsm_noop":
            for model in ["GPT 5.4", "Gemini 3.1 Pro", "Gemini Flash Lite"]:
                # Check if result file exists
                file_key = MODEL_FILE_MAP.get(model, "")
                if file_key not in result_files or result_files[file_key][1] < 100:
                    print(f"{model:<22} {'OpenRouter seq':<18} {'queued':<25} {'':>15}")

    # Write to file
    print("\n" + "=" * 90)


if __name__ == "__main__":
    main()
