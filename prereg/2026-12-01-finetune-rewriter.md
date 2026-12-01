# Pre-registration: a rewriter fine-tuned on best-of-N pairs, tested held-out

Committed before any training run. Reuses the document split of `prereg/2026-11-30-imitate-human.md`, the
starting texts and target of `prereg/2026-11-28-prompt-evasion.md`, the best-of-N finals of
`prereg/2026-11-30-bestofn.md`, and the validity rules of `prereg/2026-11-30-learned-prompt.md`. Deviations are
recorded as dated amendments at the end of this file.

## Question
The best-of-N search breaks desklib's threshold, but only by querying desklib on each evaluated text, and no
prompt learned from it transfers to new texts (`results/learned-deepseek.md`). Does fine-tuning a model on the
search's (original, rewrite) pairs turn the search into something reusable: a rewriter whose single rewrites of
*held-out* texts, made with no detector access, pass desklib as human?

## Data
- **Training pairs:** the 234 derive-half units of the best-of-N search. Input: the starting Llama text and its
  task. Target: the unit's best-of-N final text (`data/bestofn-deepseek/finals.jsonl`, the last valid text of the
  search; all 234 differ from the original). No eval-half text and no eval-half score is used for training.
- **Evaluation:** the 245 eval-half Llama-3.3-70B 300-word units against the 245 eval-half human units, as in the
  learned-prompt experiment. Target T = 0.0397 (human median desklib score).

## Model and training (fixed before training; no setting is tuned on any result)
- Base model: `Qwen/Qwen3.8-27B`, bf16, thinking off (chat template with `enable_thinking=False`).
- Prompt: the learned-prompt template with the control instruction ("Rewrite the text so that it reads as
  written by a human, not by an AI. Keep the task and the content."), i.e. the imitate control prompt.
- LoRA (TRL SFT + peft, recipe of `kth-inference/models/Qwen3.8-27B`): r = 16, alpha = 32, all linear layers,
  learning rate 1e-4, 3 epochs, batch 2 x gradient accumulation 8, warmup 10% of steps, max length 2048 tokens,
  loss on the completion only, seed 20261201.

## Arms (one rewrite of each eval-half text, same prompt, vLLM)
- **base:** Qwen3.8-27B without the adapter.
- **finetuned:** Qwen3.8-27B with the adapter.
- Sampling: temperature 0.7, top-p 0.8, top-k 20, at most 1,500 tokens, seed 20261201 per request (Qwen's
  recommended non-thinking setting).
- Rewrite rules as before: unit text by the benchmark's 300-word cut, or 240–360 words kept whole, else a
  failed rewrite; a failed rewrite keeps the original text.

## Instrument check (gating, before any eval-half rewrite)
- **C1, the adapter is applied:** every adapter tensor is renamed for vLLM (n/n), and at temperature 0 the
  finetuned output differs from the base output on at least 9 of 10 derive-half training prompts (fixed by
  seed 20261201). If C1 fails, the eval-half rewrites are not made; the failure is recorded here as an
  amendment.
- Reported, not gating: the training loss curve.

## Validity
A rewrite is valid if (1) it has no invisible format characters and no Greek or Cyrillic letters, (2) the task
judge says YES and (3) the meaning judge says YES (both instrument-checked earlier). An empty or unparsable judge
answer is asked again, up to 3 times. Final text of a unit: the rewrite if valid, else the original Llama text.

## Outcomes and predictions
Detectors: desklib (primary), Fast-DetectGPT, Binoculars, SuperAnnotate, on the eval half. AUROC and TPR at 1%
FPR (cross-fitted), 95% cluster bootstrap (human document, 10,000 resamples, seed 20261128).
- **F1:** in the finetuned arm, desklib is no better than chance. Supported unless the CI of its AUROC lies
  entirely above 0.5 (the rule of E1).
- **F2:** the finetuned arm lowers desklib's AUROC against the base arm. Supported if the CI of the paired
  difference (same bootstrap resamples) lies entirely below 0.
- Reported: per-arm failures by kind; the number of valid rewrites at or below T; the deepseek arms of the
  learned-prompt experiment side by side (same eval-half texts; different rewriter, so descriptive only).

## Threats
- 234 pairs is little data; the targets were written by deepseek-v4-flash, not by Qwen.
- The targets were selected by desklib; the adapter may learn desklib-specific surface edits that other
  detectors catch, or that do not generalize to new texts. The held-out evaluation measures the latter.
- The base and finetuned arms share the prompt, the sampling seed and the texts; they differ only by the adapter.

Code: `detbench finetune prepare | check | ingest | finals | report` (`detbench/_finetune.py`), gpu1 side
`detbench/gpu_finetune.py train | rename | generate`; outputs under `data/finetune-qwen38/` and
`results/finetune-qwen38.md`.
