#!/usr/bin/env python3
"""
model.py - Custom lm-evaluation-harness wrapper for ollama.

Implements the two core methods the harness requires:
  - loglikelihood: used by multiple-choice tasks (MMLU, HellaSwag, ARC)
  - generate_until: used by generative tasks
"""

import hashlib
import json
import logging
import math
import time
from typing import List, Tuple

import diskcache
import requests
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = "http://localhost:11434"
CACHE_DIR = ".cache/ollama_eval"


@register_model("ollama")
class OllamaLM(LM):
    """
    Wraps a locally-served ollama model for use with lm-evaluation-harness.
    """

    def __init__(
        self,
        model: str = "llama3.2:3b",
        base_url: str = OLLAMA_BASE_URL,
        temperature: float = 0.0,
        max_tokens: int = 256,
        use_cache: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Disk-based cache — keyed on (model, prompt, request_type)
        self._cache = diskcache.Cache(CACHE_DIR) if use_cache else None
        logger.info(f"OllamaLM initialized: model={model}, cache={'on' if use_cache else 'off'}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cache_key(self, prefix: str, **kwargs) -> str:
        payload = json.dumps({"model": self.model, "prefix": prefix, **kwargs}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _post(self, endpoint: str, payload: dict, retries: int = 3) -> dict:
        """POST to ollama with simple retry logic."""
        url = f"{self.base_url}{endpoint}"
        for attempt in range(retries):
            try:
                r = requests.post(url, json=payload, timeout=120)
                r.raise_for_status()
                return r.json()
            except requests.exceptions.RequestException as e:
                if attempt == retries - 1:
                    raise
                logger.warning(f"Request failed (attempt {attempt+1}/{retries}): {e}")
                time.sleep(2 ** attempt)

    def _get_logprobs(self, prompt: str) -> List[float]:
        """
        Get per-token log probabilities for a prompt via ollama's /api/generate
        with logprobs enabled. Returns list of log probs for each generated token.

        We use a trick: send the full string as prompt with num_predict=0 to score it,
        using the 'logprobs' option if available, otherwise approximate via token probs.
        """
        key = self._cache_key("logprobs", prompt=prompt)
        if self._cache is not None and key in self._cache:
            return self._cache[key]

        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": 1,   # we only want to score, not generate
                "logprobs": True,
            },
        }
        data = self._post("/api/generate", payload)

        # ollama returns logprobs in data["logprobs"] when supported
        logprobs = data.get("logprobs", [])
        result = [lp for lp in logprobs if lp is not None]

        if self._cache is not None:
            self._cache[key] = result
        return result

    def _score_continuation(self, context: str, continuation: str) -> float:
        """
        Approximate log P(continuation | context).

        Since ollama doesn't expose token-level log probs, we use a
        generation-based proxy: ask the model to generate up to
        len(continuation) tokens given context, then measure how closely
        the output matches the continuation. Exact match = 0.0 (best),
        no match = large negative number.

        This is a practical workaround that gives meaningful relative
        rankings across answer choices for multiple-choice tasks.
        """
        key = self._cache_key("score", context=context, continuation=continuation)
        if self._cache is not None and key in self._cache:
            return self._cache[key]

        # Generate a short completion from context
        max_tokens = max(len(continuation.split()) * 2, 10)
        payload = {
            "model": self.model,
            "prompt": context,
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": max_tokens,
                "stop": ["\n", "Question:", "Answer:"],
            },
        }
        data = self._post("/api/generate", payload)
        generated = data.get("response", "").strip().lower()
        target = continuation.strip().lower()

        # Score based on how well the generated text matches the continuation.
        # Use character-level overlap as a proxy for log probability.
        if not generated or not target:
            score = -10.0
        elif target in generated:
            # Full match — highest score
            score = 0.0
        else:
            # Partial match: compute character overlap ratio
            overlap = sum(c in generated for c in target) / len(target)
            # Also reward common prefix length
            prefix_len = 0
            for a, b in zip(generated, target):
                if a == b:
                    prefix_len += 1
                else:
                    break
            prefix_score = prefix_len / max(len(target), 1)
            score = -(1.0 - max(overlap, prefix_score)) * 10.0

        if self._cache is not None:
            self._cache[key] = score
        return score

    # ------------------------------------------------------------------
    # Required LM interface methods
    # ------------------------------------------------------------------

    def loglikelihood(self, requests) -> List[Tuple[float, bool]]:
        """
        For each (context, continuation) pair, return:
          (log_prob, is_greedy)

        Used by multiple-choice tasks — the harness picks whichever continuation
        has the highest log_prob as the model's answer.
        """
        results = []
        for i, request in enumerate(requests):
            context, continuation = request.args
            logger.debug(f"loglikelihood [{i+1}/{len(requests)}]: '{continuation[:40]}...'")

            score = self._score_continuation(context, continuation)

            # is_greedy: True if this continuation would be chosen greedily.
            # We approximate as True when score > -1 (reasonable threshold).
            is_greedy = score > -1.0
            results.append((score, is_greedy))

        return results

    def loglikelihood_rolling(self, requests) -> List[float]:
        """
        Score each string unconditionally (no context split).
        Used by some perplexity-based tasks.
        """
        results = []
        for request in requests:
            (string,) = request.args
            score = self._score_continuation("", string)
            results.append(score)
        return results

    def generate_until(self, requests) -> List[str]:
        """
        Generate text for each (context, gen_kwargs) pair until a stop sequence.
        Used by open-ended generative tasks.
        """
        results = []
        for i, request in enumerate(requests):
            context, gen_kwargs = request.args
            stop = gen_kwargs.get("until", [])
            max_new_tokens = gen_kwargs.get("max_new_tokens", self.max_tokens)
            temperature = gen_kwargs.get("temperature", self.temperature)

            key = self._cache_key(
                "generate",
                context=context,
                stop=str(stop),
                max_tokens=max_new_tokens,
                temperature=temperature,
            )
            if self._cache is not None and key in self._cache:
                results.append(self._cache[key])
                continue

            logger.debug(f"generate_until [{i+1}/{len(requests)}]")

            payload = {
                "model": self.model,
                "prompt": context,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_new_tokens,
                    "stop": stop if stop else [],
                },
            }
            data = self._post("/api/generate", payload)
            text = data.get("response", "").strip()

            if self._cache is not None:
                self._cache[key] = text
            results.append(text)

        return results

    # ------------------------------------------------------------------
    # Required properties
    # ------------------------------------------------------------------

    @property
    def eot_token_id(self) -> int:
        return 0  # ollama doesn't expose this directly

    @property
    def max_length(self) -> int:
        return 4096

    @property
    def max_gen_toks(self) -> int:
        return self.max_tokens

    @property
    def batch_size(self) -> int:
        return 1  # ollama processes one request at a time

    @property
    def device(self) -> str:
        return "metal"  # Apple Silicon

    def tok_encode(self, string: str) -> List[int]:
        # ollama doesn't expose a tokenizer API; return char-level approximation
        return list(string.encode("utf-8"))

    def tok_decode(self, tokens: List[int]) -> str:
        return bytes(tokens).decode("utf-8", errors="replace")