# Part E: ARC-Challenge Improvement Report

## Overview

**Benchmark:** ARC-Challenge  
**Model:** llama3.2:3b (via ollama, no finetuning)  
**Techniques attempted:** Prompt template rewriting, Chain-of-Thought (CoT)  
**Target lift:** +2.5% accuracy  

---

## Methodology

### Baseline

Minimal multiple-choice prompt mirroring the default lm-evaluation-harness ARC template:

```
The following is a multiple choice question. Reply with only the letter of the correct answer.

Question: {question}
A) ...  B) ...  C) ...  D) ...

Answer:
```

Settings: `temperature=0.0, top_k=1, top_p=1.0, seed=42`

### Prompt Rewriting

Same single-call structure as baseline with more explicit instructions: domain context
("science exam"), instruction to select the "single best" answer, and a novel suffix
`"The correct answer is ("` to prime a short, well-formatted response.

Settings: `temperature=0.0, top_k=1, top_p=1.0, seed=42, max_tokens=5, stop=[")", "\n"]`

### Chain-of-Thought (CoT)

Two-step approach: generate a reasoning trace, then extract the final answer with a
follow-up prompt `"Therefore, the answer is:"`.

Settings: `temperature=0.0, seed=42, max_tokens=300 (reasoning) + 5 (answer)`

---

## Results

| Mode | Accuracy | 95% CI | n | Correct | vs Baseline |
|---|---|---|---|---|---|
| Baseline | 67.00% | ± 9.22% | 100 | 67/100 | — |
| Prompt Rewriting | 64.00% | ± 9.41% | 100 | 64/100 | -3.00% |
| CoT | 57.00% | ± 9.70% | 100 | 57/100 | -10.00% |

Neither technique achieved the target lift. Both hurt performance relative to baseline.

---

## Ablation Study

| Component | Accuracy | Delta |
|---|---|---|
| Baseline | 67.00% | — |
| + Prompt rewriting | 64.00% | -3.00% |
| + Chain-of-thought | 57.00% | -10.00% |

CoT breakdown (vs baseline, n=100):
- CoT fixed 14 baseline errors
- CoT introduced 24 new errors
- Net: -10 questions

---

## Before / After Examples

### Cases where CoT helped

**Example 1 — Multi-step scientific reasoning**
- Question: *A physicist conducts trials increasing car speed by 20 mph each time. What is he investigating?*
- Baseline: C (wrong) → CoT: D ✓
- Analysis: CoT correctly reasoned that systematically changing one variable identifies it as the independent variable.

**Example 2 — Frequency enumeration**
- Question: *Which natural event occurs with the most frequency?*
- Baseline: C (wrong) → CoT: A ✓
- Analysis: CoT enumerated each option (sunrise=365/yr, equinox=2/yr, full moon=12/yr) and correctly identified sunrise.

**Example 3 — Comparative astronomy**
- Question: *How would the sun compare to a different-sized star placed next to it?*
- Baseline: A (wrong) → CoT: B ✓
- Analysis: CoT correctly reasoned about relative brightness and size of stars.

**Example 4 — Systems classification**
- Question: *What is the primary difference between hydraulic and pneumatic systems?*
- Baseline: A (wrong) → CoT: B ✓
- Analysis: CoT systematically eliminated incorrect options and identified liquid vs gas as the key distinction.

**Example 5 — Physics formula application**
- Question: *Which action increases gravitational force between two masses by the greatest amount?*
- Baseline: B (wrong) → CoT: C ✓
- Analysis: CoT applied F = G(m1·m2)/r² and correctly identified that halving distance quadruples force.

**Example 6 — Daily frequency**
- Question: *Which event occurs once per day?*
- Baseline: C (wrong) → CoT: A ✓
- Analysis: CoT analysed each option's cycle and correctly identified Earth's rotation.

### Cases where CoT hurt

**Example 7 — Overthinking a simple fact**
- Question: *At which temperature does water freeze?*
- Baseline: A ✓ → CoT: C ✗
- Analysis: The model knew the answer instinctively but second-guessed itself mid-trace.

**Example 8 — Plausible but wrong chain**
- Question: *A planet rotates faster after a meteorite impact. What is the most likely effect?*
- Baseline: C ✓ → CoT: A ✗
- Analysis: Constructed a coherent-sounding but physically incorrect argument about centrifugal debris.

**Example 9 — Misidentifying process order**
- Question: *Which step signals the beginning of photosynthesis?*
- Baseline: C ✓ → CoT: B ✗
- Analysis: Confused the core mechanism of photosynthesis with its starting step.

**Example 10 — Overriding a correct intuition**
- Question: *Which statement best describes the effect of the Sun on the oceans?*
- Baseline: A ✓ → CoT: C ✗
- Analysis: Argued the sun doesn't "directly" cause waves, overriding the correct answer with faulty causal logic.

---

## Root Cause Analysis

Post-hoc analysis of the baseline prediction distribution revealed a critical finding:

| Letter | Baseline predicted | Gold frequency |
|---|---|---|
| A | 17 | 23 |
| B | 27 | 26 |
| C | 42 | 33 |
| D | 13 | 17 |

The model has a strong **positional bias toward C** — predicting it 42 times when it is
correct only 33 times. The most common error was predicting C when the answer was A
(8 cases). This is a known failure mode for small models: rather than reasoning about
content, they learn positional patterns from training data.

This finding explains why both techniques failed:
- **Prompt rewriting** changed the framing but not the underlying positional bias
- **CoT** introduced reasoning errors on top of the existing bias

The correct fix — which time constraints prevented us from running — is **answer rotation
debiasing**: run each question 4 times with choices rotated into different positions, then
vote on which *content* wins most often. This directly removes the positional signal.
The implementation is included in `infer.py` as `run_debiased()`.

---

## Cost & Latency Trade-offs

| Mode | API calls/question | Relative cost |
|---|---|---|
| Baseline | 1 | 1x |
| Prompt rewriting | 1 | 1x |
| CoT | 2 | ~6x (long reasoning trace) |
| Debiased (not run) | 4 | ~4x |

---

## Exact Configuration

```
Model:        llama3.2:3b
Seed:         42
Temperature:  0.0
top_k:        1
top_p:        1.0
max_tokens:   5 (baseline/rewritten), 300+5 (CoT)
Split:        test
n_examples:   100
```

---

## Key Learnings

1. **CoT is model-size dependent.** 3B models lack reliable reasoning capacity — traces
   introduce more errors than they correct on fact-heavy benchmarks like ARC-Challenge.

2. **Positional bias is the dominant failure mode here.** 42/100 predictions were C vs
   33/100 gold C answers. No surface-level prompt change fixes this — it requires
   structural debiasing.

3. **Prompt rewriting has diminishing returns when bias is structural.** Clearer
   instructions help with format but not with the underlying distribution shift.

4. **Negative results are informative.** The failure of both techniques, combined with
   the bias analysis, points clearly to the right solution and would guide the next
   experiment.