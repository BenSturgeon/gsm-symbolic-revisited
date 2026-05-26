"""
Evaluation utilities: data loading, answer extraction, accuracy computation.

Answer extraction follows the paper's README exactly:
  1. Remove commas (so 5,000 becomes 5000)
  2. Find the last number in the response
  3. Compare as float (so 3.0 == 3)
"""

import json
import re
from pathlib import Path
from dataclasses import dataclass


@dataclass
class Question:
    id: int
    instance: int
    question: str
    answer_text: str
    gold_answer: float
    original_id: int
    original_question: str


@dataclass
class EvalResult:
    question: Question
    model_id: str
    model_response: str
    extracted_answer: float | None
    correct: bool


def load_questions(jsonl_path: str, limit: int | None = None) -> list[Question]:
    """Load questions from a GSM-Symbolic JSONL file."""
    questions = []
    with open(jsonl_path) as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            # Extract gold answer from "#### N" at end of answer field
            gold_str = obj["answer"].split("####")[-1].strip()
            gold_str = gold_str.replace(",", "").rstrip("%")
            gold = float(gold_str)

            questions.append(Question(
                id=obj["id"],
                instance=obj["instance"],
                question=obj["question"],
                answer_text=obj["answer"],
                gold_answer=gold,
                original_id=obj["original_id"],
                original_question=obj.get("original_question", ""),
            ))
            if limit and len(questions) >= limit:
                break
    return questions


def extract_final_answer(model_resp: str) -> float | None:
    """
    Extract the final numeric answer from a model response.

    Matches the paper's exact extraction heuristic from their README:
      - Remove commas
      - Find the last number
      - Return as float
    """
    if model_resp is None:
        return None
    # Truncate at "Q:" if model starts generating next question
    if "Q:" in model_resp:
        model_resp = model_resp[:model_resp.index("Q:")]

    model_resp = model_resp.replace(",", "")
    matches = re.findall(r"-?\d+\.?\d*", model_resp)
    if not matches:
        return None
    return float(matches[-1])


def evaluate_response(question: Question, model_id: str, response: str | None) -> EvalResult:
    """Evaluate a single model response against the gold answer."""
    extracted = extract_final_answer(response)
    correct = extracted is not None and abs(extracted - question.gold_answer) < 1e-6
    return EvalResult(
        question=question,
        model_id=model_id,
        model_response=response,
        extracted_answer=extracted,
        correct=correct,
    )


def compute_accuracy(results: list[EvalResult]) -> dict:
    """Compute accuracy metrics over a set of results."""
    total = len(results)
    correct = sum(1 for r in results if r.correct)
    failed_extraction = sum(1 for r in results if r.extracted_answer is None)
    return {
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total > 0 else 0.0,
        "failed_extractions": failed_extraction,
    }


def compute_per_instance_accuracy(results: list[EvalResult]) -> list[dict]:
    """
    Compute accuracy per instance (each instance = one sample of 100 templates).
    This gives us the performance distribution the paper analyzes.
    """
    from collections import defaultdict
    by_instance = defaultdict(list)
    for r in results:
        by_instance[r.question.instance].append(r)

    instance_stats = []
    for instance_id in sorted(by_instance.keys()):
        inst_results = by_instance[instance_id]
        stats = compute_accuracy(inst_results)
        stats["instance"] = instance_id
        instance_stats.append(stats)
    return instance_stats


def save_results(results: list[EvalResult], path: str) -> None:
    """Save evaluation results to JSONL."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in results:
            obj = {
                "question_id": r.question.id,
                "instance": r.question.instance,
                "model_id": r.model_id,
                "gold_answer": r.question.gold_answer,
                "extracted_answer": r.extracted_answer,
                "correct": r.correct,
                "response": r.model_response,
            }
            f.write(json.dumps(obj) + "\n")


def load_results(path: str) -> list[dict]:
    """Load saved results from JSONL."""
    results = []
    with open(path) as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))
    return results
