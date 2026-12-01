"""LoRA fine-tuning of Qwen3.8-27B on best-of-N pairs, and generation with vLLM (prereg/2026-12-01-finetune-rewriter.md).

Standalone on gpu1, recipe of kth-inference/models/Qwen3.8-27B:

    TRAIN_VENV/bin/python gpu_finetune.py train --pairs pairs.jsonl --out DIR      # TRL + peft (cu128 venv)
    python gpu_finetune.py rename DIR/adapter DIR/adapter-vllm                      # keys for vLLM's qwen3_5
    VLLM_VENV/bin/python gpu_finetune.py generate --items items.jsonl --out out.jsonl --adapter DIR/adapter-vllm

pairs.jsonl: {"prompt", "completion"}; items.jsonl: {"key", "arm" ("base" or "finetuned"), "prompt",
"temperature", optional "sampling": {top_p, top_k, max_tokens} overriding SAMPLING}. Without --adapter, generate
runs the base model only (the best-of-N rewriter, prereg/2026-12-01-external-validity.md). Prompts are plain user messages; both phases render them with the chat template, thinking off.
generate appends {"key", "arm", "raw"} to out.jsonl and skips keys already there (resumable).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

MODEL = "Qwen/Qwen3.8-27B"
SEED = 20261201
LORA = {"r": 16, "lora_alpha": 32, "target_modules": "all-linear"}
TRAIN = {"learning_rate": 1e-4, "num_train_epochs": 3, "per_device_train_batch_size": 2,
         "gradient_accumulation_steps": 8, "warmup_steps": 0.1, "max_length": 2048}
SAMPLING = {"top_p": 0.8, "top_k": 20, "max_tokens": 1500}
OLD, NEW = "base_model.model.model.layers.", "base_model.model.model.language_model.layers."


def _read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def render(tok, prompt: str) -> str:
    """The chat-templated prompt, thinking off (it ends in an empty think block)."""
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def strip_think(raw: str) -> str:
    return raw.split("</think>", 1)[1].strip() if "</think>" in raw else raw.strip()


def train(pairs: Path, out: Path) -> None:
    sys.modules["fla"] = None  # type: ignore[assignment]  # fla's backward is wrong on Hopper: torch path
    sys.modules["causal_conv1d"] = None  # type: ignore[assignment]
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    tok = AutoTokenizer.from_pretrained(MODEL)
    rows = [{"prompt": render(tok, r["prompt"]), "completion": r["completion"] + tok.eos_token} for r in _read(pairs)]
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": 0})
    cfg = SFTConfig(output_dir=str(out / "run"), loss_type="nll", bf16=True, gradient_checkpointing=True,
                    completion_only_loss=True, logging_steps=1, save_strategy="no", report_to=[], seed=SEED,
                    **TRAIN)
    tr = SFTTrainer(model=model, processing_class=tok, args=cfg, train_dataset=Dataset.from_list(rows),
                    peft_config=LoraConfig(task_type="CAUSAL_LM", **LORA))
    tr.train()
    tr.model.save_pretrained(str(out / "adapter"))
    (out / "train-log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in tr.state.log_history))
    print(f"trained on {len(rows)} pairs -> {out / 'adapter'}", flush=True)


def rename(src: Path, dst: Path) -> None:
    from safetensors.torch import load_file, save_file

    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name != "adapter_model.safetensors":
            shutil.copy2(f, dst / f.name)
    t = load_file(str(src / "adapter_model.safetensors"))
    out = {(NEW + k[len(OLD):] if k.startswith(OLD) else k): v for k, v in t.items()}
    save_file(out, str(dst / "adapter_model.safetensors"), metadata={"format": "pt"})
    n = sum(k.startswith(OLD) for k in t)
    (dst / "renamed.json").write_text(json.dumps({"renamed": n, "total": len(t)}) + "\n")
    print(f"{n}/{len(t)} tensors renamed -> {dst}", flush=True)


def generate(items: Path, out: Path, adapter: Path | None, gpu_mem: float = 0.9) -> None:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    done = {r["key"] for r in _read(out)}
    todo = [it for it in _read(items) if it["key"] not in done]
    if not todo:
        return
    if adapter is None and any(it["arm"] != "base" for it in todo):
        raise SystemExit("error: finetuned items need --adapter")
    lora_args = {"enable_lora": True, "max_lora_rank": LORA["r"]} if adapter is not None else {}
    llm = LLM(MODEL, max_model_len=4096, gpu_memory_utilization=gpu_mem, seed=SEED, **lora_args)
    tok = llm.get_tokenizer()
    lora = LoRARequest("finetuned", 1, str(adapter)) if adapter is not None else None
    for arm in ("base", "finetuned"):
        batch = [it for it in todo if it["arm"] == arm]
        if not batch:
            continue
        params = [SamplingParams(temperature=it["temperature"], seed=SEED, **(SAMPLING | it.get("sampling", {})))
                  for it in batch]
        res = llm.generate([render(tok, it["prompt"]) for it in batch], params,
                           lora_request=lora if arm == "finetuned" else None)
        with out.open("a") as f:
            for it, r in zip(batch, res, strict=True):
                f.write(json.dumps({"key": it["key"], "arm": arm, "raw": strip_think(r.outputs[0].text),
                                    "finish_reason": r.outputs[0].finish_reason}, ensure_ascii=False) + "\n")
        print(f"{arm}: {len(batch)} generated", flush=True)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = a.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--pairs", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rename")
    r.add_argument("src", type=Path)
    r.add_argument("dst", type=Path)
    g = sub.add_parser("generate")
    g.add_argument("--items", type=Path, required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--adapter", type=Path, help="LoRA adapter (renamed for vLLM); omit for the base model only")
    g.add_argument("--gpu-mem", type=float, default=0.9, help="vLLM gpu_memory_utilization")
    args = a.parse_args()
    if args.cmd == "train":
        train(args.pairs, args.out)
    elif args.cmd == "rename":
        rename(args.src, args.dst)
    else:
        generate(args.items, args.out, args.adapter, args.gpu_mem)


if __name__ == "__main__":
    main()
