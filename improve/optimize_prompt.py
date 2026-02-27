#!/usr/bin/env python3
"""
optimize_prompt.py - Prompt templates for ARC-Challenge evaluation.

Templates:
  baseline   — bare multiple-choice format (mirrors lm-eval default)
  rewritten  — optimized single-call template with clearer instructions
  cot        — chain-of-thought: reason before answering
"""


def format_choices(choices: list[str], labels: list[str]) -> str:
    return "\n".join(f"{label}) {text}" for label, text in zip(labels, choices))


def baseline_prompt(question: str, choices: list[str], labels: list[str]) -> str:
    """
    Minimal prompt — just the question and choices, answer immediately.
    Mirrors the default lm-evaluation-harness ARC template.
    """
    return (
        f"The following is a multiple choice question. "
        f"Reply with only the letter of the correct answer.\n\n"
        f"Question: {question}\n"
        f"{format_choices(choices, labels)}\n\n"
        f"Answer:"
    )


def rewritten_prompt(question: str, choices: list[str], labels: list[str]) -> str:
    """
    Rewritten template — same single-call structure as baseline but with
    more explicit instructions to reduce format errors and encourage
    careful selection.

    Key changes vs baseline:
      - Establishes domain context (science exam) to prime relevant knowledge
      - Tells the model to select the BEST answer, not just any answer
      - Reminds the model only one answer is correct
      - Uses "The correct answer is (" as the prompt suffix — the open
        parenthesis primes the model to complete with a letter and closing
        paren, strongly discouraging verbose output
    """
    return (
        f"You are answering a science exam question. "
        f"Read the question carefully and select the single best answer. "
        f"Only one of the choices is correct. "
        f"Respond with just the letter ({'/'.join(labels)}) and nothing else.\n\n"
        f"Question: {question}\n\n"
        f"{format_choices(choices, labels)}\n\n"
        f"The correct answer is ("
    )


def cot_prompt(question: str, choices: list[str], labels: list[str]) -> str:
    """
    Chain-of-thought prompt — asks the model to reason step by step
    before producing a final answer.
    """
    return (
        f"The following is a multiple choice science question. "
        f"Think through the problem step by step, then state your final answer.\n\n"
        f"Question: {question}\n"
        f"{format_choices(choices, labels)}\n\n"
        f"Let's think step by step:\n"
    )


def extract_answer(text: str, labels: list[str]) -> str | None:
    """
    Parse the model's output to extract a single answer letter.

    Tries several strategies in order:
      1. Look for "Answer: X" on its own line
      2. Look for "The answer is X"
      3. Look for a standalone letter at the end of the response
      4. Look for any valid label letter in the text
    """
    import re

    text = text.strip()
    valid = set(labels)

    # Strategy 1: explicit "Answer: X" line
    m = re.search(r"(?i)answer\s*:\s*([A-Z])", text)
    if m and m.group(1) in valid:
        return m.group(1)

    # Strategy 2: "the answer is X"
    m = re.search(r"(?i)the answer is\s+([A-Z])", text)
    if m and m.group(1) in valid:
        return m.group(1)

    # Strategy 3: lone letter at end of response
    m = re.search(r"\b([A-Z])\s*[.)]?\s*$", text)
    if m and m.group(1) in valid:
        return m.group(1)

    # Strategy 4: first valid letter anywhere in text
    for char in text:
        if char in valid:
            return char

    return None


if __name__ == "__main__":
    q = "Which of the following best explains why metals conduct electricity?"
    c = ["They have free-moving electrons", "They are shiny", "They are dense", "They have high melting points"]
    l = ["A", "B", "C", "D"]

    print("=== BASELINE PROMPT ===")
    print(baseline_prompt(q, c, l))
    print("\n=== REWRITTEN PROMPT ===")
    print(rewritten_prompt(q, c, l))
    print("\n=== COT PROMPT ===")
    print(cot_prompt(q, c, l))