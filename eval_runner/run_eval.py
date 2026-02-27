#!/usr/bin/env python3
"""
run_eval.py - Run lm-evaluation-harness benchmarks against the ollama endpoint.

Usage:
  python eval_runner/run_eval.py                         # all tasks
  python eval_runner/run_eval.py --tasks mmlu,hellaswag  # specific tasks
  python eval_runner/run_eval.py --tasks science_qa --num-fewshot 0
  python eval_runner/run_eval.py --no-cache              # disable prompt cache
"""

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path

# Make sure our custom model is importable
sys.path.insert(0, str(Path(__file__).parent))
import model  # noqa: F401  registers OllamaLM via @register_model

import lm_eval
from lm_eval import evaluator
from lm_eval.utils import make_table

RESULTS_DIR = Path("eval_runner/results")
CUSTOM_TASKS_DIR = Path("eval_runner/custom_tasks")

DEFAULT_TASKS = [
    "mmlu",
    "hellaswag",
    "science_qa",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run evals against ollama")
    parser.add_argument("--model", default="llama3.2:3b", help="ollama model name")
    parser.add_argument(
        "--tasks",
        default=",".join(DEFAULT_TASKS),
        help="Comma-separated task names",
    )
    parser.add_argument("--num-fewshot", type=int, default=5, help="Number of few-shot examples")
    parser.add_argument(
        "--limit",
        type=float,
        default=None,
        help="Fraction or count of examples to evaluate (e.g. 0.1 for 10%%)",
    )
    parser.add_argument("--no-cache", action="store_true", help="Disable the prompt cache")
    parser.add_argument("--output-suffix", default="", help="Suffix for the results filename")
    return parser.parse_args()


def build_model_args(args) -> str:
    parts = [f"model={args.model}"]
    if args.no_cache:
        parts.append("use_cache=False")
    return ",".join(parts)


def extract_rows(results: dict) -> list:
    """Extract per-task accuracy rows from results dict."""
    rows = []
    for task, metrics in results.get("results", {}).items():
        acc = metrics.get("acc,none") or metrics.get("acc_norm,none") or metrics.get("acc")
        stderr = (
            metrics.get("acc_stderr,none")
            or metrics.get("acc_norm_stderr,none")
            or metrics.get("acc_stderr")
        )
        if acc is not None:
            rows.append({
                "task": task,
                "accuracy": round(acc * 100, 4),
                "stderr": round(stderr * 100, 4) if stderr else None,
            })
    return rows


def print_summary_table(results: dict):
    """Print a clean human-readable summary."""
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    rows = extract_rows(results)
    if rows:
        print(f"{'Task':<30} {'Accuracy':>10} {'Stderr':>10}")
        print("-" * 52)
        for r in rows:
            stderr_str = f"±{r['stderr']:.2f}%" if r["stderr"] is not None else "N/A"
            print(f"{r['task']:<30} {r['accuracy']:>9.2f}% {stderr_str:>10}")
    print("=" * 60)


def save_results(results: dict, suffix: str = ""):
    """Save full results JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"results_{timestamp}{('_' + suffix) if suffix else ''}.json"
    path = RESULTS_DIR / fname
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"JSON saved to:    {path}")
    return path


def save_csv(results: dict, suffix: str = ""):
    """Save summary table as CSV."""
    rows = extract_rows(results)
    if not rows:
        print("No accuracy metrics found — CSV not written.")
        return

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"summary_{timestamp}{('_' + suffix) if suffix else ''}.csv"
    path = RESULTS_DIR / fname

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task", "accuracy", "stderr"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"CSV saved to:     {path}")


def main():
    args = parse_args()
    tasks = [t.strip() for t in args.tasks.split(",")]

    print(f"Model:      {args.model}")
    print(f"Tasks:      {tasks}")
    print(f"Few-shot:   {args.num_fewshot}")
    print(f"Limit:      {args.limit or 'all examples'}")
    print(f"Cache:      {'disabled' if args.no_cache else 'enabled'}")
    print()

    # Register custom tasks directory
    task_manager = lm_eval.tasks.TaskManager(
        include_path=str(CUSTOM_TASKS_DIR.absolute())
    )

    results = evaluator.simple_evaluate(
        model="ollama",
        model_args=build_model_args(args),
        tasks=tasks,
        num_fewshot=args.num_fewshot,
        limit=args.limit,
        log_samples=True,
        task_manager=task_manager,
    )

    print(make_table(results))
    print_summary_table(results)

    print()
    save_results(results, suffix=args.output_suffix)
    save_csv(results, suffix=args.output_suffix)


if __name__ == "__main__":
    main()