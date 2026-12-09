"""Local LLM judge (assignment addition).

Drop-in replacement for the gpt-4o scorer used by train/utils.py (training
reward) and test/calculate_score_unified.py (evaluation). It sends the same
judge prompt to a local vLLM OpenAI-compatible server and parses the reply into
the caller's pydantic `response_format` with vLLM's structured output.
Enabled by setting JUDGE_BASE_URL (e.g. http://localhost:8000/v1).

Part 2: replies are capped at JUDGE_MAX_TOKENS (default 1024) with a request
timeout, because a few structured replies otherwise ran to the 32k context and
timed out the scorer; a reply that hits the cap is retried once with 4x the
cap. A remaining judge failure counts as "incorrect" and is logged as
JUDGE_FAILURE so it can be counted.
"""

import os
import sys

from openai import OpenAI


class LocalJudge:
    def __init__(self, model_string=None, base_url=None):
        self.model_string = model_string or os.environ.get("JUDGE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
        self.client = OpenAI(base_url=base_url or os.environ["JUDGE_BASE_URL"], api_key="EMPTY",
                             timeout=float(os.environ.get("JUDGE_TIMEOUT", "120")), max_retries=1)
        self.max_tokens = int(os.environ.get("JUDGE_MAX_TOKENS", "1024"))

    def __call__(self, prompt, response_format=None, **kwargs):
        messages = [{"role": "user", "content": prompt}]
        if response_format is None:
            reply = self.client.chat.completions.create(
                model=self.model_string, messages=messages, temperature=0, max_tokens=self.max_tokens)
            return reply.choices[0].message.content
        error = None
        for max_tokens in (self.max_tokens, 4 * self.max_tokens):  # retry once with a larger cap
            try:
                reply = self.client.beta.chat.completions.parse(
                    model=self.model_string, messages=messages, temperature=0, max_tokens=max_tokens,
                    response_format=response_format)
                parsed = reply.choices[0].message.parsed
                if parsed is None:
                    raise ValueError("empty structured reply")
                return parsed
            except Exception as exc:
                error = exc
                if "Length" not in type(exc).__name__:
                    break
        if error is not None:  # truncated/invalid JSON or timeout: count as incorrect
            print(f"JUDGE_FAILURE {type(error).__name__}: {str(error)[:120]}", file=sys.stderr, flush=True)
            return response_format.model_validate({"analysis": f"judge failure: {type(error).__name__}", "true_false": False})
