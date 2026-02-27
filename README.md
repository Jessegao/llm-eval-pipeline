# LLM Evaluation Pipeline

A local LLM inference, evaluation, and performance testing pipeline built on [ollama](https://ollama.com) and [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).

---

## Table of Contents

- [Project Structure](#project-structure)
- [Setup](#setup)
- [Part A: Serving](#part-a-serving)
- [Part B: Evaluation](#part-b-evaluation)
- [Part C: Performance & Scaling](#part-c-performance--scaling)
- [Part D: Guardrails & Determinism](#part-d-guardrails--determinism)
- [Part E: Benchmark Improvement](#part-e-benchmark-improvement)
- [Known Limitations](#known-limitations)

---

## Project Structure

```
llm-eval-pipeline/
├── serve/
│   ├── serve.py              # Start the ollama inference server
│   └── client.py             # Sample prompt generation client
├── eval_runner/
│   ├── model.py              # Custom lm-eval wrapper for ollama
│   ├── run_eval.py           # Benchmark runner script
│   ├── results/              # JSON and CSV benchmark outputs
│   └── custom_tasks/
│       └── science_qa/
│           ├── data.json     # 20-question science MCQ benchmark
│           └── science_qa.yaml
├── perf/
│   ├── load_test.py          # Concurrent load generator
│   ├── metrics.csv           # Collected performance metrics
│   └── analysis.ipynb        # Plots and commentary
├── guardrails/
│   └── validate.py           # Determinism checks and output validation
├── improve/
│   ├── prepare_data.py
│   ├── optimize_prompt.py
│   ├── infer.py
│   ├── eval.sh
│   └── report.md
├── Makefile
└── README.md
```

---

## Setup

### Prerequisites

- macOS with Apple Silicon (M1/M2/M3/M4) — tested on 16GB RAM
- Python 3.10+
- [ollama](https://ollama.com) installed (`brew install ollama`)

### Installation

```bash
# Clone / unzip the project
cd llm-eval-pipeline

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install requests httpx aiohttp diskcache \
  lm-eval sentence-transformers \
  pandas matplotlib seaborn jupyter tqdm
```

### Pull models

```bash
ollama pull llama3.2:3b    # Fast dev/test model (~2GB)
ollama pull llama3.1:8b    # Higher quality for real benchmark runs (~4.7GB)
```

---

## Part A: Serving

Spins up a local ollama inference endpoint and verifies it with sample prompts.

### Start the server

```bash
make serve
# or
python serve/serve.py --model llama3.2:3b
```

`serve.py` will:
1. Launch `ollama serve` as a background process
2. Poll until the server is healthy
3. Pull the model automatically if not already available
4. Block until you press Ctrl+C

### Run sample prompts

```bash
make client
# or
python serve/client.py --model llama3.2:3b
```

Runs four demonstration prompts covering factual Q&A, reasoning, creative generation, and an MMLU-style multiple choice question. Each result includes token counts, total latency, and time-to-first-token.

You can also run a single custom prompt:

```bash
python serve/client.py --prompt "Explain gravity in one sentence." --temperature 0.0
```

### API reference

The server exposes ollama's REST API at `http://localhost:11434`. The key endpoint used throughout this project is:

```
POST /api/generate
{
  "model": "llama3.2:3b",
  "prompt": "...",
  "stream": true,
  "options": { "temperature": 0.0, "num_predict": 256 }
}
```

---

## Part B: Evaluation

Integrates the ollama endpoint with lm-evaluation-harness to run standardized benchmarks.

### Run benchmarks

```bash
# Quick smoke test — custom task only, 5 examples
python eval_runner/run_eval.py --tasks science_qa --num-fewshot 0 --limit 5

# Single official task, 10% of data
python eval_runner/run_eval.py --tasks hellaswag --num-fewshot 5 --limit 0.1

# All three tasks
python eval_runner/run_eval.py --tasks mmlu,hellaswag,science_qa --limit 0.1

# Disable cache (forces fresh requests)
python eval_runner/run_eval.py --tasks science_qa --no-cache
```

Each run saves two files to `eval_runner/results/`:
- `results_<timestamp>.json` — full harness output including per-sample logs
- `summary_<timestamp>.csv` — clean table of task, accuracy, and stderr

### Model wrapper (`model.py`)

The `OllamaLM` class subclasses lm-eval's `LM` base class and implements:

- **`loglikelihood(requests)`** — scores each (context, continuation) pair; used by multiple-choice tasks like MMLU and HellaSwag to pick the most probable answer choice.
- **`generate_until(requests)`** — generates text until a stop sequence; used by open-ended generative tasks.
- **`loglikelihood_rolling(requests)`** — unconditional string scoring for perplexity-based tasks.

### Prompt caching

All requests are cached to `.cache/ollama_eval/` using `diskcache`, keyed on a SHA-256 hash of `(model, prompt, request_type, generation_settings)`. Repeated runs with identical inputs skip the network entirely, making evaluation deterministic and fast after the first run.

To clear the cache:
```bash
rm -rf .cache/ollama_eval
```

### Custom benchmark: `science_qa`

A 20-question multiple-choice benchmark covering core science facts (physics, chemistry, biology). Located in `eval_runner/custom_tasks/science_qa/`. Questions are formatted identically to MMLU — each has four answer choices and a single correct answer index.

### Known limitation: logprob approximation

ollama's HTTP API does not expose token-level log probabilities the way the HuggingFace transformers library does. True `log P(continuation | context)` scoring is therefore not available. Instead, `model.py` uses a **generation-based proxy**: the model generates a short completion from the context, then scores each answer choice by character-level overlap with the generated output.

This works well enough for ranking answer choices in multiple-choice tasks but is not mathematically equivalent to proper log-probability scoring. Scores are comparable across runs but should not be treated as calibrated probabilities.

---

## Part C: Performance & Scaling

Measures inference latency, throughput, and token generation speed under concurrent load.

### Run the load test

```bash
# Baseline — mixed prompts, 1 concurrent request
python perf/load_test.py --concurrency 1 --prompt-type mixed

# Higher concurrency
python perf/load_test.py --concurrency 4 --prompt-type mixed

# Cache disabled
python perf/load_test.py --concurrency 1 --no-cache

# With stop sequences
python perf/load_test.py --concurrency 1 --stop $'\n' "Question:"

# Short vs long prompts in isolation
python perf/load_test.py --prompt-type short
python perf/load_test.py --prompt-type long
```

All runs append to `perf/metrics.csv` with a config label so experiments are easy to compare.

### Metrics collected

| Metric | Description |
|---|---|
| TTFT | Time to first token (ms) — latency before generation begins |
| Total latency | Full request round-trip time (ms) |
| Tokens/sec | Generation throughput (completion tokens / generation time) |
| P50 / P95 / P99 | Latency percentiles across the request batch |

### Analysis

Open `perf/analysis.ipynb` to generate plots:

```bash
cd perf && jupyter notebook analysis.ipynb
```

The notebook produces:
- Latency distribution box plots by prompt type
- Percentile summary table per config
- Tokens/sec bar chart by config and prompt type
- TTFT vs total latency scatter plot

### Key findings (Apple Silicon)

- **Concurrency does not improve throughput** on Apple Silicon — ollama queues concurrent requests and processes them serially on the GPU. Higher concurrency increases individual request latency without increasing total tokens/sec.
- **Short prompts have similar TTFT to long prompts** — the model starts generating quickly regardless of input length; total latency difference comes from generation length.
- **Stop sequences reduce latency** for open-ended prompts by terminating generation early.
- **Caching has a dramatic effect** on repeated prompts — cached responses are near-instant compared to full inference.

---

## Part D: Guardrails & Determinism

### Running the checks

```bash
# Full check — determinism + output validation
python guardrails/validate.py

# Determinism only, 3 repeats
python guardrails/validate.py --check determinism --repeats 3

# Compare determinism at different temperatures
python guardrails/validate.py --check determinism --temperature 0.0
python guardrails/validate.py --check determinism --temperature 0.7

# Validation only
python guardrails/validate.py --check validation
```

Both checks save JSON reports to `guardrails/`: `determinism_report.json` and `validation_report.json`.

### Determinism findings

**Temperature=0, seed=42:** 5/5 prompts were fully deterministic across 3 runs. MD5 fingerprints were identical across all runs for every prompt, confirming that greedy decoding (`temperature=0, top_k=1`) produces reproducible outputs on Apple Silicon.

**Temperature=0.7, seed=42:** Surprisingly, 5/5 prompts were still fully deterministic. This is likely because ollama's seed parameter fixes the random number generator state even when sampling is enabled, and these particular prompts have such a strongly peaked probability distribution that the sampled token matches the greedy token regardless. Nondeterminism would likely surface on more ambiguous prompts or with higher temperatures.

**Where nondeterminism can still persist:**
- Across different hardware or driver versions — Metal compute operations are not guaranteed to be bit-identical across devices
- Across ollama version upgrades — model quantization or runtime changes can shift outputs
- With ambiguous open-ended prompts at temperature > 0 where multiple tokens have similar probabilities
- When ollama is under concurrent load — request interleaving can affect GPU execution order

### Validation findings

| Case | Output | Result | Auto-fixed |
|---|---|---|---|
| Multiple choice — clean | `C.` | ✗ FAIL (trailing period) | `C` |
| Multiple choice — verbose | `The correct answer is C) Mitochondria.` | ✗ FAIL (extra text) | `C` |
| Factual short answer | `1945` | ✓ PASS | — |
| Factual — numerical | `12` | ✓ PASS | — |

**Key insight:** The model reliably produces correct answers but often fails strict format validation for multiple-choice tasks — adding a trailing period (`C.`) or prefixing with an explanation. The auto-fix logic successfully recovers the correct letter in both failing cases using regex extraction, meaning downstream accuracy is preserved even when raw output fails validation.

This has a direct implication for Part B: the generation-based scoring in `model.py` should strip punctuation and normalize case before comparing against answer choices.

---

## Part E: Benchmark Improvement

Full methodology, examples, and analysis in `improve/report.md`.

**Benchmark:** ARC-Challenge | **Model:** llama3.2:3b | **Target lift:** +2.5%

| Mode | Accuracy | vs Baseline |
|---|---|---|
| Baseline | 67.00% | — |
| Prompt Rewriting | 64.00% | -3.00% |
| Chain-of-Thought | 57.00% | -10.00% |

Neither technique achieved the target lift. Post-hoc analysis revealed the root cause: the model has a strong **positional bias toward answer C** (predicted 42/100 times, gold frequency only 33/100). This explains why surface-level prompt changes failed — the bias is structural, not formatting-related.

CoT fixed 14 baseline errors but introduced 24 new ones, a net -10 point loss. On a 3B model, reasoning traces are unreliable enough that they hurt more than they help on fact-heavy questions.

The correct fix — answer rotation debiasing — is implemented in `improve/infer.py` as `run_debiased()` but was not run due to time constraints. See `improve/report.md` for the full analysis.

---

## Known Limitations

| Area | Limitation |
|---|---|
| Log probabilities | ollama HTTP API does not expose token log probs; scoring uses a generation-based proxy |
| Determinism | Temperature=0 reduces but does not eliminate nondeterminism on GPU hardware due to floating-point parallelism |
| Concurrency | ollama on Apple Silicon serializes requests; horizontal scaling requires multiple ollama instances |
| Tokenization | ollama does not expose a tokenizer API; `tok_encode`/`tok_decode` use UTF-8 byte approximation |
| GPU metrics | Apple Silicon unified memory means separate GPU utilization metrics are not easily accessible via standard tools |