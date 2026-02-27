#!/usr/bin/env python3
"""
client.py - Sample client for the ollama inference endpoint.
Demonstrates basic generation, streaming, and structured usage.
Usage: python client.py [--model llama3.2:3b]
"""

import argparse
import json
import time
import requests

OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2:3b"


def generate(
    prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 256,
    stream: bool = False,
    stop: list[str] | None = None,
) -> dict:
    """
    Send a generation request to the ollama API.
    Returns a dict with 'text', 'prompt_tokens', 'completion_tokens', 'duration_ms'.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    if stop:
        payload["options"]["stop"] = stop

    start = time.time()
    response = requests.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json=payload,
        stream=stream,
        timeout=120,
    )
    response.raise_for_status()

    if stream:
        full_text = ""
        first_token_time = None
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line)
                token = chunk.get("response", "")
                if token and first_token_time is None:
                    first_token_time = time.time()
                full_text += token
                if chunk.get("done"):
                    duration_ms = (time.time() - start) * 1000
                    ttft_ms = (first_token_time - start) * 1000 if first_token_time else None
                    return {
                        "text": full_text,
                        "prompt_tokens": chunk.get("prompt_eval_count", 0),
                        "completion_tokens": chunk.get("eval_count", 0),
                        "duration_ms": duration_ms,
                        "ttft_ms": ttft_ms,
                    }
    else:
        data = response.json()
        duration_ms = (time.time() - start) * 1000
        return {
            "text": data.get("response", ""),
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "duration_ms": duration_ms,
            "ttft_ms": None,
        }


def run_sample_prompts(model: str):
    """Run a handful of demo prompts to verify the endpoint works."""

    samples = [
        {
            "label": "Factual Q&A",
            "prompt": "What is the capital of Japan? Answer in one word.",
            "temperature": 0.0,
            "max_tokens": 10,
        },
        {
            "label": "Reasoning",
            "prompt": (
                "If a train travels 60 miles per hour and needs to cover 150 miles, "
                "how long will the journey take? Show your working."
            ),
            "temperature": 0.0,
            "max_tokens": 128,
        },
        {
            "label": "Creative generation",
            "prompt": "Write a two-sentence story about a robot who learns to paint.",
            "temperature": 0.8,
            "max_tokens": 100,
        },
        {
            "label": "Multiple-choice (MMLU-style)",
            "prompt": (
                "The following is a multiple choice question.\n\n"
                "Which of the following best describes the function of mitochondria?\n"
                "A) Protein synthesis\n"
                "B) Energy production\n"
                "C) Cell division\n"
                "D) Lipid storage\n\n"
                "Answer:"
            ),
            "temperature": 0.0,
            "max_tokens": 5,
            "stop": ["\n"],
        },
    ]

    print(f"Running {len(samples)} sample prompts against model: {model}\n")
    print("=" * 60)

    for i, sample in enumerate(samples, 1):
        print(f"\n[{i}] {sample['label']}")
        print(f"Prompt: {sample['prompt'][:80]}{'...' if len(sample['prompt']) > 80 else ''}")

        result = generate(
            prompt=sample["prompt"],
            model=model,
            temperature=sample.get("temperature", 0.7),
            max_tokens=sample.get("max_tokens", 128),
            stream=True,
            stop=sample.get("stop"),
        )

        print(f"Response: {result['text'].strip()}")
        print(
            f"Stats: {result['prompt_tokens']} prompt tokens | "
            f"{result['completion_tokens']} completion tokens | "
            f"{result['duration_ms']:.0f}ms total"
            + (f" | {result['ttft_ms']:.0f}ms TTFT" if result["ttft_ms"] else "")
        )
        print("-" * 60)


def main():
    parser = argparse.ArgumentParser(description="Test the ollama inference endpoint")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", help="Run a single custom prompt instead of samples")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    if args.prompt:
        result = generate(
            prompt=args.prompt,
            model=args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            stream=True,
        )
        print(result["text"])
    else:
        run_sample_prompts(args.model)


if __name__ == "__main__":
    main()