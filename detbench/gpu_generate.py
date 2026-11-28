"""Generate AI counterparts with an open-weight model on gpu1 (vLLM, offline batch).

Standalone (only vllm needed): reads jobs JSONL (from `detbench generate --prompts`-style rows:
id, human_id, generator, domain, prompt), writes rows in the `data/ai.jsonl` format.

    python gpu_generate.py --model Qwen/Qwen3.6-27B --jobs jobs.jsonl --out ai-qwen.jsonl

Sampling: the model's own generation_config defaults (pre-registration: "each model's default
temperature"), max 4,000 new tokens. Thinking models answer without a thinking block
(enable_thinking=False); any <think>...</think> left in the output is removed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_MD = re.compile(r"^\s*(#+(\s.*)?|\*\*[^*]+\*\*\s*:?\s*)$")


def clean(text: str) -> str:
    text = _THINK.sub("", text)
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
    a = p.parse_args()

    from vllm import LLM

    done = set()
    if a.out.exists():
        done = {json.loads(x)["id"] for x in a.out.read_text().splitlines() if x.strip()}
    jobs = [json.loads(x) for x in a.jobs.read_text().splitlines() if x.strip()]
    jobs = [j for j in jobs if j["generator"] == a.model and j["id"] not in done][: a.limit]
    if not jobs:
        return
    llm = LLM(model=a.model, max_model_len=8192, gpu_memory_utilization=0.9)
    params = llm.get_default_sampling_params()
    params.max_tokens = a.max_tokens
    convs = [[{"role": "user", "content": j["prompt"]}] for j in jobs]
    outs = llm.chat(convs, params, chat_template_kwargs={"enable_thinking": False})
    with a.out.open("a") as f:
        for j, o in zip(jobs, outs):
            c = o.outputs[0]
            text = clean(c.text)
            f.write(json.dumps({**j, "model_reported": a.model, "finish_reason": c.finish_reason,
                                "raw": c.text, "text": text, "words": len(text.split()),
                                "sampling": {"temperature": params.temperature, "top_p": params.top_p}},
                               ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
