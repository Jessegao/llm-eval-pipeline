#!/usr/bin/env python3
"""
load_test.py - Concurrent load generator for the ollama inference endpoint.

Measures:
  - Time to first token (TTFT)
  - Tokens per second (TPOT)
  - P50 / P95 / P99 latency
  - Total throughput

Usage:
  python perf/load_test.py                          # default settings
  python perf/load_test.py --concurrency 4          # 4 concurrent workers
  python perf/load_test.py --prompt-type long       # long prompts only
  python perf/load_test.py --no-cache               # disable ollama KV cache
"""

import argparse
import asyncio
import csv
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import aiohttp

OLLAMA_BASE_URL = "http://localhost:11434"
METRICS_DIR = Path("perf")

# -----------------------------------------------------------------------
# Prompt bank: short vs long
# -----------------------------------------------------------------------
PROMPTS = {
    "short": [
        "What is the capital of France?",
        "Name the planets in our solar system.",
        "What is 17 multiplied by 13?",
        "Who wrote Hamlet?",
        "What is the boiling point of water in Celsius?",
        "Define the word 'ephemeral'.",
        "What year did World War II end?",
        "Name three primary colors.",
    ],
    "long": [
        (
            "You are a historian. Write a detailed three-paragraph summary of the causes "
            "of World War I, covering the alliance systems, nationalism, imperial rivalries, "
            "and the immediate trigger of the assassination of Archduke Franz Ferdinand."
        ),
        (
            "Explain the difference between supervised, unsupervised, and reinforcement "
            "learning in machine learning. Give a concrete real-world example of each, "
            "and describe the type of data and feedback mechanism each approach requires."
        ),
        (
            "Write a detailed explanation of how the TCP/IP protocol stack works, covering "
            "each layer from physical to application, what responsibilities each layer has, "
            "and how data is encapsulated as it moves down and decapsulated as it moves up."
        ),
        (
            "Describe the major schools of philosophical thought regarding the nature of "
            "consciousness, including dualism, physicalism, functionalism, and panpsychism. "
            "What are the key arguments for and against each position?"
        ),
    ],
}


# -----------------------------------------------------------------------
# Core async request function
# -----------------------------------------------------------------------
async def send_request(
    session: aiohttp.ClientSession,
    prompt: str,
    model: str,
    max_tokens: int,
    use_cache: bool,
    stop_sequences: list[str],
) -> dict:
    """
    Send a streaming generation request and collect timing metrics.
    Returns a dict of metrics for this single request.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
        "options": {
            "temperature": 0.0,
            "num_predict": max_tokens,
            "stop": stop_sequences,
            # Disable KV cache when requested
            **({"num_keep": 0} if not use_cache else {}),
        },
    }

    t_start = time.perf_counter()
    t_first_token = None
    total_tokens = 0
    generated_text = ""
    error = None

    try:
        async with session.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=120),
        ) as resp:
            resp.raise_for_status()
            async for line in resp.content:
                line = line.strip()
                if not line:
                    continue
                chunk = json.loads(line)
                token = chunk.get("response", "")

                if token and t_first_token is None:
                    t_first_token = time.perf_counter()

                generated_text += token
                total_tokens += 1

                if chunk.get("done"):
                    # ollama reports eval_count (completion tokens) in the final chunk
                    total_tokens = chunk.get("eval_count", total_tokens)
                    break

    except Exception as e:
        error = str(e)

    t_end = time.perf_counter()

    ttft_ms = (t_first_token - t_start) * 1000 if t_first_token else None
    total_ms = (t_end - t_start) * 1000
    # Tokens per second over the generation window (excluding TTFT)
    generation_time = (t_end - t_first_token) if t_first_token else None
    tps = total_tokens / generation_time if generation_time and generation_time > 0 else None

    return {
        "prompt_length": "long" if len(prompt) > 200 else "short",
        "prompt_chars": len(prompt),
        "total_tokens": total_tokens,
        "ttft_ms": round(ttft_ms, 2) if ttft_ms else None,
        "total_ms": round(total_ms, 2),
        "tokens_per_sec": round(tps, 2) if tps else None,
        "error": error,
    }


# -----------------------------------------------------------------------
# Load generator
# -----------------------------------------------------------------------
async def run_load_test(
    prompts: list[str],
    model: str,
    concurrency: int,
    max_tokens: int,
    use_cache: bool,
    stop_sequences: list[str],
) -> list[dict]:
    """
    Send all prompts concurrently (up to `concurrency` at a time).
    Returns list of metric dicts.
    """
    semaphore = asyncio.Semaphore(concurrency)
    results = []

    async def bounded_request(prompt: str):
        async with semaphore:
            return await send_request(
                session, prompt, model, max_tokens, use_cache, stop_sequences
            )

    connector = aiohttp.TCPConnector(limit=concurrency)
    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [bounded_request(p) for p in prompts]
        completed = 0
        for coro in asyncio.as_completed(tasks):
            result = await coro
            results.append(result)
            completed += 1
            status = f"✓" if not result["error"] else "✗"
            tps_str = f"{result['tokens_per_sec']:.1f} tok/s" if result["tokens_per_sec"] else "N/A"
            ttft_str = f"{result['ttft_ms']:.0f}ms TTFT" if result["ttft_ms"] else "N/A"
            print(
                f"  [{completed}/{len(tasks)}] {status} "
                f"{result['prompt_length']:5s} | {ttft_str:12s} | "
                f"{result['total_ms']:.0f}ms total | {tps_str}"
            )

    return results


# -----------------------------------------------------------------------
# Metrics computation
# -----------------------------------------------------------------------
def compute_percentiles(values: list[float]) -> dict:
    if not values:
        return {"p50": None, "p95": None, "p99": None, "mean": None}
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    return {
        "p50": round(sorted_vals[int(n * 0.50)], 2),
        "p95": round(sorted_vals[int(n * 0.95)], 2),
        "p99": round(sorted_vals[min(int(n * 0.99), n - 1)], 2),
        "mean": round(statistics.mean(sorted_vals), 2),
    }


def summarize(results: list[dict], label: str):
    successful = [r for r in results if not r["error"]]
    failed = len(results) - len(successful)

    print(f"\n{'='*60}")
    print(f"RESULTS: {label}")
    print(f"{'='*60}")
    print(f"Total requests:  {len(results)}")
    print(f"Successful:      {len(successful)}")
    print(f"Failed:          {failed}")

    if not successful:
        print("No successful requests.")
        return

    total_latencies = [r["total_ms"] for r in successful]
    ttft_latencies = [r["ttft_ms"] for r in successful if r["ttft_ms"]]
    tps_values = [r["tokens_per_sec"] for r in successful if r["tokens_per_sec"]]

    total_pct = compute_percentiles(total_latencies)
    ttft_pct = compute_percentiles(ttft_latencies)

    print(f"\nTotal latency (ms):")
    print(f"  Mean: {total_pct['mean']}  P50: {total_pct['p50']}  P95: {total_pct['p95']}  P99: {total_pct['p99']}")
    print(f"\nTime to first token (ms):")
    print(f"  Mean: {ttft_pct['mean']}  P50: {ttft_pct['p50']}  P95: {ttft_pct['p95']}  P99: {ttft_pct['p99']}")
    if tps_values:
        print(f"\nTokens per second:")
        print(f"  Mean: {statistics.mean(tps_values):.1f}  Min: {min(tps_values):.1f}  Max: {max(tps_values):.1f}")


def save_metrics(all_results: list[dict], config_label: str):
    """Append all results to metrics.csv."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    path = METRICS_DIR / "metrics.csv"
    file_exists = path.exists()

    fieldnames = [
        "timestamp", "config", "prompt_length", "prompt_chars",
        "total_tokens", "ttft_ms", "total_ms", "tokens_per_sec", "error",
    ]

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        for r in all_results:
            writer.writerow({
                "timestamp": datetime.now().isoformat(),
                "config": config_label,
                **{k: r.get(k) for k in fieldnames if k not in ("timestamp", "config")},
            })

    print(f"\nMetrics appended to: {path}")


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(description="Load test the ollama endpoint")
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument(
        "--prompt-type",
        choices=["short", "long", "mixed"],
        default="mixed",
        help="Which prompts to use",
    )
    parser.add_argument(
        "--concurrency", type=int, default=2,
        help="Number of concurrent requests",
    )
    parser.add_argument(
        "--max-tokens", type=int, default=128,
        help="Max tokens to generate per request",
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Disable ollama KV cache",
    )
    parser.add_argument(
        "--stop", nargs="*", default=[],
        help="Stop sequences (e.g. --stop '\\n' 'Q:')",
    )
    parser.add_argument(
        "--repeats", type=int, default=1,
        help="Repeat the prompt bank N times (increases total request count)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Build prompt list
    if args.prompt_type == "mixed":
        prompts = PROMPTS["short"] + PROMPTS["long"]
    else:
        prompts = PROMPTS[args.prompt_type]
    prompts = prompts * args.repeats

    config_label = (
        f"model={args.model} "
        f"concurrency={args.concurrency} "
        f"prompt_type={args.prompt_type} "
        f"cache={'off' if args.no_cache else 'on'}"
    )

    print(f"Config:      {config_label}")
    print(f"Prompts:     {len(prompts)} total")
    print(f"Max tokens:  {args.max_tokens}")
    print(f"Stop seqs:   {args.stop or 'none'}")
    print()

    results = asyncio.run(
        run_load_test(
            prompts=prompts,
            model=args.model,
            concurrency=args.concurrency,
            max_tokens=args.max_tokens,
            use_cache=not args.no_cache,
            stop_sequences=args.stop,
        )
    )

    summarize(results, label=config_label)
    save_metrics(results, config_label=config_label)


if __name__ == "__main__":
    main()