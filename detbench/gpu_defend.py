"""Fine-tune desklib on best-of-N texts, on gpu1 (prereg/2026-12-02-defender.md, arm b1) or on emails
(prereg/2026-12-22-email-finetune.md, arm A2).

Standalone, next to gpu_score.py (whose desklib_model loads the released and the fine-tuned model alike):

    python gpu_defend.py --train train.jsonl --out defender/model [--epochs 2] [--epoch-texts 8000]

train.jsonl rows: {"text", "label"} (1 = AI, 0 = human). Each epoch draws EPOCH_TEXTS texts with replacement,
half human, half AI (uniform within a class); all weights trained, BCE on desklib's single logit, AdamW
lr 1e-5 with linear decay after 10% warm-up, bf16 autocast (--amp fp16: with loss scaling), seed 20261202 unless --seed. `--epochs 0` saves the released
weights unchanged (the instrument check that saving and loading reproduce desklib's scores).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from gpu_score import DESKLIB, MAX_LEN, desklib_model

SEED = 20261202
LR = 1e-5
BATCH = 16
EPOCH_TEXTS = 8000
WARMUP = 0.1


def balanced_batches(rows: list[dict], n_texts: int, batch: int, rng: random.Random) -> list[list[dict]]:
    """n_texts drawn with replacement, half label 0 and half label 1, shuffled, cut into batches."""
    by = {0: [r for r in rows if r["label"] == 0], 1: [r for r in rows if r["label"] == 1]}
    draw = [rng.choice(by[i % 2]) for i in range(n_texts)]
    rng.shuffle(draw)
    return [draw[i:i + batch] for i in range(0, len(draw), batch)]


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--train", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--epochs", type=int, default=2)
    a.add_argument("--epoch-texts", type=int, default=EPOCH_TEXTS)
    a.add_argument("--seed", type=int, default=SEED)
    a.add_argument("--amp", choices=("bf16", "fp16"), default="bf16", help="fp16 (loss scaling): GPUs without bf16")
    a.add_argument("--micro", type=int, default=BATCH, help="texts per forward pass; gradients add up to BATCH")
    a.add_argument("--checkpointing", action="store_true", help="recompute activations: less memory, same gradients")
    args = a.parse_args()

    import torch
    from transformers import get_linear_schedule_with_warmup

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    rows = [json.loads(x) for x in args.train.read_text().splitlines() if x.strip()]
    tok, model = desklib_model(DESKLIB)
    model = model.to("cuda:0")
    epochs = [balanced_batches(rows, args.epoch_texts, BATCH, rng) for _ in range(args.epochs)]
    total = sum(len(e) for e in epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * total), max(total, 1))
    loss_fn = torch.nn.BCEWithLogitsLoss(reduction="sum")
    amp = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.amp]
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp == "fp16")
    skipped = 0
    if args.checkpointing:
        model.model.gradient_checkpointing_enable()
    model.train()
    model.float()
    step = 0
    for ep, batches in enumerate(epochs):
        for b in batches:
            mean = 0.0
            for i in range(0, len(b), args.micro):
                part = b[i:i + args.micro]
                e = tok([r["text"] for r in part], padding=True, truncation=True, max_length=MAX_LEN,
                        return_tensors="pt").to("cuda:0")
                y = torch.tensor([float(r["label"]) for r in part], device="cuda:0")
                with torch.autocast("cuda", dtype=amp):
                    logit = model(e["input_ids"], e["attention_mask"]).squeeze(-1)
                loss = loss_fn(logit.float(), y) / len(b)
                scaler.scale(loss).backward()
                mean += loss.item()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            skipped += scaler.get_scale() < before  # fp16 overflow: the step was not taken
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 50 == 0:
                mem = torch.cuda.max_memory_allocated() / 2**30
                print(f"epoch {ep} step {step}/{total} loss {mean:.4f} skipped {skipped} peak {mem:.1f} GB", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"saved {args.out} after {step} steps, {skipped} skipped", flush=True)


if __name__ == "__main__":
    main()
