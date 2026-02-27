#!/usr/bin/env python3
"""
infer.py - Run baseline and CoT inference on ARC-Challenge.

Modes:
  baseline       — bare prompt, temperature=0, greedy
  cot            — chain-of-thought prompt, temperature=0
  cot_sc         — CoT + self-consistency (k samples, majority vote)

Usage:
  python improve/infer.py --mode baseline --limit 100
  python improve/infer.py --mode cot      --limit 100
  python improve/infer.py --mode cot_sc   --limit 100 --sc-samples 5
  python improve/infer.py --mode all      --limit 100
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import requests

import sys
sys.path.insert(0, str(Path(__file__).parent))
from optimize_prompt import baseline_prompt, rewritten_prompt, cot_prompt, extract_answer

OLLAMA_BASE_URL = "http://localhost:11434"
DATA_DIR  = Path("improve/data")
OUT_DIR   = Path("improve/results")
DEFAULT_MODEL = "llama3.2:3b"


# -----------------------------------------------------------------------
# Ollama client
# -----------------------------------------------------------------------

def generate(
    prompt: str,
    model: str,
    temperature: float = 0.0,
    max_tokens: int = 256,
    seed: int = 42,
    stop: list[str] | None = None,
) -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": 1.0,
            "seed": seed,
            "num_predict": max_tokens,
            "stop": stop or [],
        },
    }
    r = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=180)
    r.raise_for_status()
    return r.json().get("response", "").strip()


# -----------------------------------------------------------------------
# Inference modes
# -----------------------------------------------------------------------

def run_baseline(example: dict, model: str) -> dict:
    prompt = baseline_prompt(
        example["question"], example["choices"], example["labels"]
    )
    raw = generate(prompt, model=model, temperature=0.0, max_tokens=5, stop=["\n"])
    predicted = extract_answer(raw, example["labels"])
    correct = predicted == example["answer_letter"]
    return {
        "id": example["id"],
        "mode": "baseline",
        "question": example["question"],
        "answer_letter": example["answer_letter"],
        "predicted": predicted,
        "correct": correct,
        "raw_output": raw,
        "reasoning": None,
    }


def run_rewritten(example: dict, model: str) -> dict:
    prompt = rewritten_prompt(
        example["question"], example["choices"], example["labels"]
    )
    # The prompt ends with "The correct answer is (" which primes a short answer
    raw = generate(prompt, model=model, temperature=0.0, max_tokens=5, stop=[")", "\n"])
    predicted = extract_answer(raw, example["labels"])
    correct = predicted == example["answer_letter"]
    return {
        "id": example["id"],
        "mode": "rewritten",
        "question": example["question"],
        "answer_letter": example["answer_letter"],
        "predicted": predicted,
        "correct": correct,
        "raw_output": raw,
        "reasoning": None,
    }


def run_cot(example: dict, model: str, temperature: float = 0.0, seed: int = 42) -> dict:
    prompt = cot_prompt(
        example["question"], example["choices"], example["labels"]
    )
    # CoT needs more tokens to reason through the problem
    raw = generate(prompt, model=model, temperature=temperature, max_tokens=300, seed=seed)

    # Append "Answer:" and ask for the final letter on a new generation
    # This two-step approach gives cleaner extraction than hoping the model
    # formats its answer correctly mid-stream.
    followup_prompt = prompt + raw + "\n\nTherefore, the answer is:"
    answer_raw = generate(
        followup_prompt, model=model, temperature=0.0, max_tokens=5, stop=["\n"]
    )

    predicted = extract_answer(answer_raw, example["labels"])
    # Fallback: try extracting directly from the reasoning trace
    if predicted is None:
        predicted = extract_answer(raw, example["labels"])

    correct = predicted == example["answer_letter"]
    return {
        "id": example["id"],
        "mode": "cot",
        "question": example["question"],
        "answer_letter": example["answer_letter"],
        "predicted": predicted,
        "correct": correct,
        "raw_output": answer_raw,
        "reasoning": raw,
    }


def run_cot_sc(example: dict, model: str, k: int = 5) -> dict:
    """
    Self-consistency: run CoT k times at temperature > 0, take majority vote.
    Diversity in reasoning traces leads to more robust final answers.
    """
    votes = []
    traces = []
    for i in range(k):
        result = run_cot(example, model=model, temperature=0.4, seed=42 + i)
        if result["predicted"]:
            votes.append(result["predicted"])
        traces.append(result["reasoning"])

    if votes:
        predicted = Counter(votes).most_common(1)[0][0]
    else:
        predicted = None

    correct = predicted == example["answer_letter"]
    return {
        "id": example["id"],
        "mode": "cot_sc",
        "question": example["question"],
        "answer_letter": example["answer_letter"],
        "predicted": predicted,
        "correct": correct,
        "raw_output": f"votes={votes}",
        "reasoning": traces[0] if traces else None,
        "all_votes": votes,
    }


# -----------------------------------------------------------------------
# Evaluation runner
# -----------------------------------------------------------------------

def evaluate(examples: list[dict], mode: str, model: str, sc_samples: int) -> list[dict]:
    results = []
    n = len(examples)
    correct_count = 0

    for i, ex in enumerate(examples):
        t0 = time.time()
        if mode == "baseline":
            result = run_baseline(ex, model)
        elif mode == "cot":
            result = run_cot(ex, model)
        elif mode == "rewritten":
            result = run_rewritten(ex, model)
        elif mode == "cot_sc":
            result = run_cot_sc(ex, model, k=sc_samples)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        elapsed = time.time() - t0
        correct_count += result["correct"]
        running_acc = correct_count / (i + 1) * 100

        status = "✓" if result["correct"] else "✗"
        print(
            f"  [{i+1:>3}/{n}] {status} "
            f"pred={result['predicted'] or '?'} "
            f"gold={result['answer_letter']} "
            f"| running acc={running_acc:.1f}% "
            f"| {elapsed:.1f}s"
        )
        results.append(result)

    return results


def compute_accuracy(results: list[dict]) -> dict:
    total = len(results)
    correct = sum(r["correct"] for r in results)
    acc = correct / total if total else 0
    # 95% Wilson confidence interval approximation
    import math
    z = 1.96
    p = acc
    n = total
    ci = z * math.sqrt(p * (1 - p) / n) if n > 0 else 0
    return {
        "n": total,
        "correct": correct,
        "accuracy": round(acc * 100, 2),
        "ci_95": round(ci * 100, 2),
    }


def save_results(results: list[dict], mode: str, acc: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{mode}_results.json"
    output = {"mode": mode, "accuracy": acc, "results": results}
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to: {path}")


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--mode",
        choices=["baseline", "rewritten", "cot", "cot_sc", "all"],
        default="all",
    )
    parser.add_argument(
        "--limit", type=int, default=100,
        help="Number of test examples to evaluate",
    )
    parser.add_argument(
        "--sc-samples", type=int, default=5,
        help="Number of CoT samples for self-consistency",
    )
    parser.add_argument(
        "--split", default="test", choices=["test", "validation"],
    )
    return parser.parse_args()


def main():
    args = parse_args()

    data_path = DATA_DIR / f"{args.split}.json"
    if not data_path.exists():
        raise SystemExit(f"Data not found at {data_path}. Run: python improve/prepare_data.py")

    with open(data_path) as f:
        all_examples = json.load(f)

    examples = all_examples[: args.limit]
    print(f"Loaded {len(examples)} examples from {data_path}")

    modes = ["baseline", "rewritten", "cot", "cot_sc"] if args.mode == "all" else [args.mode]
    summary = {}

    for mode in modes:
        print(f"\n{'='*60}")
        print(f"MODE: {mode.upper()}  (model={args.model})")
        print(f"{'='*60}")

        results = evaluate(examples, mode=mode, model=args.model, sc_samples=args.sc_samples)
        acc = compute_accuracy(results)
        save_results(results, mode=mode, acc=acc)
        summary[mode] = acc

        print(f"\nAccuracy: {acc['accuracy']}% ± {acc['ci_95']}% (95% CI, n={acc['n']})")

    if len(summary) > 1:
        print(f"\n{'='*60}")
        print("SUMMARY")
        print(f"{'='*60}")
        print(f"{'Mode':<12} {'Accuracy':>10} {'95% CI':>10} {'n':>6}")
        print("-" * 42)
        for mode, acc in summary.items():
            print(f"{mode:<12} {acc['accuracy']:>9.2f}% ±{acc['ci_95']:>7.2f}% {acc['n']:>6}")

        baseline_acc = summary.get("baseline", {}).get("accuracy", 0)
        for mode, acc in summary.items():
            if mode != "baseline":
                lift = acc["accuracy"] - baseline_acc
                print(f"\n  {mode} lift over baseline: {lift:+.2f}%")


if __name__ == "__main__":
    main()