# Guardrails & Determinism

## What I Tested

### 1. Deterministic Mode

Deterministic mode is implemented in `validate.py` using the following settings passed to ollama:

```python
{
    "temperature": 0.0,   # greedy decoding — always pick highest probability token
    "top_p": 1.0,         # no nucleus sampling truncation
    "top_k": 1,           # only consider the single most probable token
    "seed": 42,           # fix the RNG state
}
```

I ran 5 prompts × 3 repeats under two conditions:

**Condition A — temperature=0.0, seed=42**
All 5 prompts were fully deterministic. MD5 fingerprints were identical across all 3 runs
for every prompt.

**Condition B — temperature=0.7, seed=42**
All 5 prompts were still fully deterministic. The explicit seed appears to fix ollama's
RNG state even when sampling is enabled, and these prompts have a strongly peaked
probability distribution such that the sampled token matches the greedy token regardless
of temperature.

### 2. Output Validation

I tested 4 prompt/output pairs against layered validation rules:

| Case | Raw Output | Passed | Auto-fixed |
|---|---|---|---|
| Multiple choice — clean prompt | `C.` | ✗ (trailing period) | `C` |
| Multiple choice — no format instruction | `The correct answer is C) Mitochondria.` | ✗ (verbose) | `C` |
| Factual short answer | `1945` | ✓ | — |
| Factual numerical | `12` | ✓ | — |

Two rule types were applied:

- **Format rules** — regex patterns that the output must match (e.g. `^[ABCD]$` for multiple choice)
- **Content rules** — validators for length, non-emptiness, and absence of refusal phrases

For failing cases, **auto-fix logic** uses regex extraction to recover a valid answer from
verbose output. Both failing cases were successfully auto-fixed to the correct letter,
meaning downstream accuracy is preserved even when raw format validation fails.

---

## Where Nondeterminism Persists

Despite temperature=0 and explicit seeds, true bit-level determinism is not guaranteed in
all circumstances. The following are known sources of residual nondeterminism:

**Hardware and driver variation**
Metal compute operations on Apple Silicon are not guaranteed to produce bit-identical
results across different devices, OS versions, or Metal driver updates. Results are
reproducible on the same machine but may differ on another.

**Ollama version changes**
Model quantization, runtime optimizations, or prompt formatting changes between ollama
versions can shift outputs even with identical settings and seeds. Always pin your ollama
version for reproducible benchmark runs.

**Concurrent load**
When ollama receives multiple simultaneous requests, GPU execution ordering can vary,
potentially affecting outputs. All determinism tests were run with a single request at
a time to avoid this.

**Ambiguous open-ended prompts at temperature > 0**
The prompts used in testing have strongly peaked distributions (clear factual answers),
so sampling temperature had no observable effect. For more creative or ambiguous prompts,
nondeterminism would surface at temperature > 0 even with a fixed seed.

**Practical recommendation:** For fully reproducible evaluation runs, use `temperature=0,
top_k=1, seed=42` and run requests serially. Cache results to disk (as implemented in
`eval_runner/model.py`) so repeated runs are both deterministic and fast.
