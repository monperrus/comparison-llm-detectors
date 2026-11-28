"""Generate AI counterparts with an open-weight model on gpu1 (vLLM, offline batch).

Standalone (only vllm needed): reads jobs JSONL (from `detbench generate --prompts`-style rows:
id, human_id, generator, domain, prompt), writes rows in the `data/ai.jsonl` format.

    python gpu_generate.py --model Qwen/Qwen3.6-27B --jobs jobs.jsonl --out ai-qwen.jsonl

Sampling: the model's own generation_config defaults (pre-registration: "each model's default
temperature"), max 4,000 new tokens. Thinking models answer without a thinking block
(enable_thinking=False); any <think>...</think> left in the output is removed; gpt-oss keeps only its
final channel. An empty result goes to OUT-rejects.jsonl and is retried once on the next run.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_MD = re.compile(r"^\s*(#+(\s.*)?|\*\*[^*]+\*\*\s*:?\s*)$")


def final_channel(text: str) -> str:
    """gpt-oss (harmony) answers as 'analysis...assistantfinal<answer>': keep the answer; a reply
    that never reaches the final channel has no answer (empty string)."""
    if "assistantfinal" in text:
        return text.rsplit("assistantfinal", 1)[1]
    if text.startswith("analysis"):
        return ""
    return text


def clean(text: str) -> str:
    text = _THINK.sub("", final_channel(text))
    lines = [ln for ln in text.splitlines() if not _MD.match(ln)]
    text = " ".join(ln.strip() for ln in lines if ln.strip()).replace("**", "")
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--jobs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--max-tokens", type=int, default=4000)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    a = p.parse_args()

    from vllm import LLM

    rejects = a.out.with_name(a.out.stem + "-rejects.jsonl")
    done: set[str] = set()
    tries: Counter[str] = Counter()
    if a.out.exists():
        done = {json.loads(x)["id"] for x in a.out.read_text().splitlines() if x.strip()}
    if rejects.exists():
        tries = Counter(json.loads(x)["id"] for x in rejects.read_text().splitlines() if x.strip())
    jobs = [json.loads(x) for x in a.jobs.read_text().splitlines() if x.strip()]
    # pre-registration: an empty generation is regenerated once, then dropped
    jobs = [j for j in jobs if j["generator"] == a.model and j["id"] not in done and tries[j["id"]] < 2][: a.limit]
    if not jobs:
        return
    # max_num_seqs 256: hybrid Mamba models (Qwen3.6) have fewer cache blocks than the default 1024
    llm = LLM(model=a.model, max_model_len=a.max_tokens + 4480, gpu_memory_utilization=a.gpu_memory_utilization,
              max_num_seqs=256)
    params = llm.get_default_sampling_params()
    params.max_tokens = a.max_tokens
    convs = [[{"role": "user", "content": j["prompt"]}] for j in jobs]
    outs = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": False})
    with a.out.open("a") as f, rejects.open("a") as fr:
        for j, o in zip(jobs, outs):
            c = o.outputs[0]
            text = clean(c.text)
            (f if text else fr).write(json.dumps({**j, "model_reported": a.model, "finish_reason": c.finish_reason,
                                "raw": c.text, "text": text, "words": len(text.split()),
                                "sampling": {"temperature": params.temperature, "top_p": params.top_p}},
                               ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
