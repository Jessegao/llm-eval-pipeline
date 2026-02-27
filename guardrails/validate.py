#!/usr/bin/env python3
"""
guardrails/validate.py - Determinism checks and output validation.

Two responsibilities:
  1. Determinism: verify that temperature=0 produces identical outputs
     across repeated runs, and document where nondeterminism persists.
  2. Validation: regex/schema checks for custom task outputs.

Usage:
  python guardrails/validate.py --check determinism
  python guardrails/validate.py --check validation
  python guardrails/validate.py --check all
"""

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import requests

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"
RESULTS_DIR = Path("guardrails")


# -----------------------------------------------------------------------
# Ollama client (deterministic mode)
# -----------------------------------------------------------------------

def generate(
    prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.0,
    seed: int = 42,
    max_tokens: int = 128,
    stop: list[str] | None = None,
) -> str:
    """
    Generate in deterministic mode:
      - temperature=0 (greedy decoding)
      - top_p=1 (no nucleus sampling)
      - seed set explicitly
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "top_p": 1.0,
            "top_k": 1,        # greedy — always pick highest prob token
            "seed": seed,
            "num_predict": max_tokens,
            "stop": stop or [],
        },
    }
    r = requests.post(f"{OLLAMA_BASE_URL}/api/generate", json=payload, timeout=120)
    r.raise_for_status()
    return r.json().get("response", "").strip()


def fingerprint(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:8]


# -----------------------------------------------------------------------
# Part 1: Determinism checks
# -----------------------------------------------------------------------

DETERMINISM_PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "What is 12 multiplied by 12? Answer with just the number.",
    "Name the three states of matter. Be concise.",
    "Complete the sentence: The sky is",
    "What comes after Monday? Answer in one word.",
]


@dataclass
class DeterminismResult:
    prompt: str
    responses: list[str]
    is_deterministic: bool
    fingerprints: list[str]


def check_determinism(
    model: str,
    n_repeats: int = 3,
    temperature: float = 0.0,
    seed: int = 42,
) -> list[DeterminismResult]:
    """
    Run each prompt n_repeats times and check if outputs are identical.
    """
    results = []
    print(f"\nDeterminism check — {n_repeats} repeats per prompt, temp={temperature}, seed={seed}")
    print("=" * 65)

    for prompt in DETERMINISM_PROMPTS:
        responses = []
        for i in range(n_repeats):
            resp = generate(prompt, model=model, temperature=temperature, seed=seed)
            responses.append(resp)
            time.sleep(0.2)  # small pause between requests

        fingerprints = [fingerprint(r) for r in responses]
        is_deterministic = len(set(responses)) == 1

        status = "✓ DETERMINISTIC" if is_deterministic else "✗ NONDETERMINISTIC"
        print(f"\n{status}")
        print(f"  Prompt:      {prompt}")
        for i, (resp, fp) in enumerate(zip(responses, fingerprints)):
            print(f"  Run {i+1} [{fp}]: {resp[:80]}")

        results.append(DeterminismResult(
            prompt=prompt,
            responses=responses,
            is_deterministic=is_deterministic,
            fingerprints=fingerprints,
        ))

    n_det = sum(r.is_deterministic for r in results)
    print(f"\n{'='*65}")
    print(f"Summary: {n_det}/{len(results)} prompts fully deterministic")

    return results


def save_determinism_report(results: list[DeterminismResult], model: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "model": model,
        "n_prompts": len(results),
        "n_deterministic": sum(r.is_deterministic for r in results),
        "prompts": [
            {
                "prompt": r.prompt,
                "is_deterministic": r.is_deterministic,
                "responses": r.responses,
                "fingerprints": r.fingerprints,
            }
            for r in results
        ],
    }
    path = RESULTS_DIR / "determinism_report.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to: {path}")


# -----------------------------------------------------------------------
# Part 2: Output validation
# -----------------------------------------------------------------------

@dataclass
class ValidationRule:
    name: str
    description: str
    pattern: re.Pattern | None = None
    validator: Callable[[str], bool] | None = None
    fix: Callable[[str], str] | None = None  # optional auto-correction


@dataclass
class ValidationResult:
    prompt: str
    raw_output: str
    passed: bool
    rule_name: str
    fixed_output: str | None = None


# Rules for science_qa style outputs (multiple choice: A/B/C/D)
MULTIPLE_CHOICE_RULES = [
    ValidationRule(
        name="single_letter_answer",
        description="Output should be a single letter A, B, C, or D",
        pattern=re.compile(r"^[ABCD]$"),
        fix=lambda s: re.search(r"\b([ABCD])\b", s.upper()).group(1)
        if re.search(r"\b([ABCD])\b", s.upper()) else None,
    ),
    ValidationRule(
        name="no_extra_content",
        description="Output should not contain explanations or extra text",
        validator=lambda s: len(s.strip()) <= 10,
        fix=lambda s: s.strip()[0] if s.strip() and s.strip()[0] in "ABCD" else None,
    ),
]

# Rules for short factual answers
FACTUAL_RULES = [
    ValidationRule(
        name="non_empty",
        description="Output must not be empty",
        validator=lambda s: len(s.strip()) > 0,
    ),
    ValidationRule(
        name="reasonable_length",
        description="Output should be under 500 characters",
        validator=lambda s: len(s) < 500,
    ),
    ValidationRule(
        name="no_refusal",
        description="Output should not be a refusal or apology",
        pattern=re.compile(
            r"^(i (can't|cannot|am unable|don't know)|sorry|i apologize)",
            re.IGNORECASE,
        ),
        validator=lambda s: not re.match(
            r"^(i (can't|cannot|am unable|don't know)|sorry|i apologize)",
            s.strip(),
            re.IGNORECASE,
        ),
    ),
]


VALIDATION_CASES = [
    {
        "label": "Multiple choice — clean",
        "prompt": (
            "Answer with a single letter only (A, B, C, or D).\n\n"
            "What is the chemical symbol for gold?\n"
            "A) Go\nB) Gd\nC) Au\nD) Ag\n\nAnswer:"
        ),
        "rules": MULTIPLE_CHOICE_RULES,
        "stop": ["\n"],
    },
    {
        "label": "Multiple choice — likely verbose",
        "prompt": (
            "What is the powerhouse of the cell?\n"
            "A) Nucleus\nB) Ribosome\nC) Mitochondria\nD) Golgi apparatus\n\nAnswer:"
        ),
        "rules": MULTIPLE_CHOICE_RULES,
        "stop": ["\n"],
    },
    {
        "label": "Factual short answer",
        "prompt": "What year did World War II end? Answer with just the year.",
        "rules": FACTUAL_RULES,
        "stop": ["\n"],
    },
    {
        "label": "Factual — numerical",
        "prompt": "What is 144 divided by 12? Answer with just the number.",
        "rules": [
            ValidationRule(
                name="is_numeric",
                description="Output should be a number",
                pattern=re.compile(r"^\d+(\.\d+)?$"),
                fix=lambda s: re.search(r"\d+", s).group() if re.search(r"\d+", s) else None,
            )
        ],
        "stop": ["\n"],
    },
]


def validate_output(output: str, rules: list[ValidationRule]) -> tuple[bool, str, str | None]:
    """
    Run all rules against the output.
    Returns (passed, rule_name, fixed_output).
    """
    for rule in rules:
        passed = True

        if rule.pattern:
            # If pattern given, output must NOT match the pattern for refusal rules,
            # or MUST match for format rules. We distinguish by rule name convention:
            if "no_" in rule.name:
                # "no_X" rules: pattern indicates a BAD match
                passed = not rule.pattern.search(output.strip())
            else:
                # format rules: pattern indicates a GOOD match
                passed = bool(rule.pattern.match(output.strip()))

        if rule.validator:
            passed = passed and rule.validator(output.strip())

        if not passed:
            fixed = None
            if rule.fix:
                try:
                    fixed = rule.fix(output.strip())
                except Exception:
                    fixed = None
            return False, rule.name, fixed

    return True, "all_passed", None


def check_validation(model: str) -> list[ValidationResult]:
    results = []
    print(f"\nOutput validation — model: {model}")
    print("=" * 65)

    for case in VALIDATION_CASES:
        output = generate(
            prompt=case["prompt"],
            model=model,
            temperature=0.0,
            max_tokens=32,
            stop=case.get("stop"),
        )

        passed, failed_rule, fixed = validate_output(output, case["rules"])
        status = "✓ PASS" if passed else f"✗ FAIL [{failed_rule}]"

        print(f"\n{status}")
        print(f"  Label:  {case['label']}")
        print(f"  Output: '{output}'")
        if not passed and fixed:
            print(f"  Fixed:  '{fixed}'")
        elif not passed:
            print(f"  Fixed:  (no auto-fix available)")

        results.append(ValidationResult(
            prompt=case["prompt"],
            raw_output=output,
            passed=passed,
            rule_name=failed_rule,
            fixed_output=fixed,
        ))

    n_pass = sum(r.passed for r in results)
    print(f"\n{'='*65}")
    print(f"Summary: {n_pass}/{len(results)} outputs passed validation")
    return results


def save_validation_report(results: list[ValidationResult], model: str):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "model": model,
        "n_cases": len(results),
        "n_passed": sum(r.passed for r in results),
        "cases": [
            {
                "prompt": r.prompt[:100],
                "raw_output": r.raw_output,
                "passed": r.passed,
                "failed_rule": r.rule_name,
                "fixed_output": r.fixed_output,
            }
            for r in results
        ],
    }
    path = RESULTS_DIR / "validation_report.json"
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to: {path}")


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Guardrails: determinism and validation checks")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--check",
        choices=["determinism", "validation", "all"],
        default="all",
    )
    parser.add_argument(
        "--repeats", type=int, default=3,
        help="Number of repeats per prompt for determinism check",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="Temperature for determinism check (use >0 to test nondeterminism)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.check in ("determinism", "all"):
        det_results = check_determinism(
            model=args.model,
            n_repeats=args.repeats,
            temperature=args.temperature,
            seed=args.seed,
        )
        save_determinism_report(det_results, model=args.model)

    if args.check in ("validation", "all"):
        val_results = check_validation(model=args.model)
        save_validation_report(val_results, model=args.model)


if __name__ == "__main__":
    main()