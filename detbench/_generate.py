"""Content briefs and fully generated AI counterparts (pre-registration, Data section).

API generators go through `~/bin/best-effort-completions.py --model NAME` (no fallback, so the
model is exactly the one named). Open-weight generators run on gpu1 from the same prompts
(`prompts.jsonl`, see `detbench prompts`).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from ._text import normalize

BEST_EFFORT = Path(os.environ.get("BEST_EFFORT", Path.home() / "bin" / "best-effort-completions.py"))
BRIEF_MODEL = "claude-haiku-4.5"
API_GENERATORS = ("claude-haiku-4.5", "claude-sonnet-5-5", "gpt-5.6-terra", "kimi-k3", "azure/deepseek-flash")
GPU_GENERATORS = (
    "RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic",
    "Qwen/Qwen3.6-27B",
    "google/gemma-3-27b-it",
    "openai/gpt-oss-20b",
)
MAX_TOKENS = 4000  # Amendment 1: reasoning models need room before the answer

BRIEF_PROMPT = (
    "Summarize the content of the following text in one sentence of at most 40 words. "
    "Describe what it says (topic, main claims or position), not how it is written. "
    "Output only the sentence.\n\nTEXT:\n{text}"
)


RETRY_MAX_TOKENS = 16000  # Amendment 4: the single retry of an empty generation


class LLMError(RuntimeError):
    pass


class EmptyGeneration(LLMError):
    """The backend answered but produced no text: a generation attempt (Amendment 4)."""


def complete(model: str, prompt: str, max_tokens: int = MAX_TOKENS, timeout: int = 600,
             temperature: float | None = None) -> dict:
    """One chat completion; returns {'text', 'model'}; raises LLMError on failure or empty text.
    temperature None leaves the backend's default sampling."""
    return _complete(["--model", model], model, prompt, max_tokens, timeout, temperature)


def complete_tier(tier: str, prompt: str, max_tokens: int = MAX_TOKENS, timeout: int = 600) -> dict:
    """As `complete`, on the first working backend of a best-effort tier; 'model' says which answered."""
    return _complete(["--tier", tier], f"tier {tier}", prompt, max_tokens, timeout)


def _complete(sel: list[str], model: str, prompt: str, max_tokens: int, timeout: int,
              temperature: float | None = None) -> dict:
    payload: dict = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}
    if temperature is not None:
        payload["temperature"] = temperature
    try:
        r = subprocess.run(
            [str(BEST_EFFORT), *sel], input=json.dumps(payload), capture_output=True, text=True, check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise LLMError(f"{model}: no answer in {timeout} s") from e
    if r.returncode != 0:
        raise LLMError(f"{model}: exit {r.returncode}: {(r.stdout + r.stderr).strip()[-300:]}")
    d = json.loads(r.stdout)
    msg = d["choices"][0]["message"]
    text = (msg.get("content") or "").strip()
    if not text:
        raise EmptyGeneration(f"{model}: empty content (finish_reason={d['choices'][0].get('finish_reason')})")
    return {"text": text, "model": d.get("model", model), "finish_reason": d["choices"][0].get("finish_reason")}


def brief_prompt(row: dict) -> str:
    return BRIEF_PROMPT.format(text=row["text"])


def generation_prompt(row: dict, brief: str) -> str:
    """Task + title + brief + target length; never the human text."""
    n = row["words"]
    tail = f"Write about {n} words. Output only the text itself, with no title, heading or comment."
    d = row["domain"]
    if d == "arxiv":
        return (f'Write the abstract of a computer science research paper titled "{row["title"]}". '
                f"What the paper does: {brief} {tail}")
    if d == "iclr":
        return (f'You are a reviewer for ICLR 2021. Write your review of the submission titled "{row["title"]}". '
                f"Gist of your review: {brief} {tail}")
    if d in ("essay_native", "essay_nonnative"):
        _, grade, assignment = row["task"].split("|", 2)
        return (f"Write an essay for the following school assignment, as a student in {grade}. "
                f"Assignment: {assignment} Main position and content of the essay: {brief} {tail}")
    if d == "wikipedia":
        return (f'Write the Wikipedia article "{row["title"]}" as continuous prose '
                f"(no headings, lists, infobox or references). Content: {brief} {tail}")
    raise ValueError(f"no generation prompt for domain {d}")


def clean_generation(text: str) -> str:
    return normalize(text)
