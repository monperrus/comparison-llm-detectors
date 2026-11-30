# Pre-registration: a deepseek prompt learned with desklib's scores, tested held-out

Committed before any optimization step. Reuses the document split of `prereg/2026-11-30-imitate-human.md`,
the starting texts and target of `prereg/2026-11-28-prompt-evasion.md`, and the meaning judge of
`prereg/2026-11-30-bestofn.md`. Deviations are recorded as dated amendments at the end of this file.

## Question
Can something learned on training texts with access to desklib's scores — a prompt — make deepseek-v4-flash's
single rewrites of *held-out* texts, produced with no detector access, indistinguishable from human text for
desklib? This separates training (detector access) from evaluation (none), unlike the evasion loop and the
best-of-N search, which query desklib on the evaluated texts themselves.

## Data and split
- **Split:** the document halves of the imitate experiment (`detbench/_imitate.py: half`).
- **Training:** derive-half starting texts only. **Evaluation:** the 245 eval-half Llama-3.3-70B 300-word units
  against the 245 eval-half human units; desklib is never queried on them before the final scoring.
- **Starting texts:** the evasion experiment's Llama units (every detector catches them). Target T = 0.0397.

## Arms (one rewrite of each eval-half text, deepseek-v4-flash, `--model azure/deepseek-flash`)
All use the template `TEMPLATE` of `detbench/_learned.py` with an instruction:
- **control:** "Rewrite the text so that it reads as written by a human, not by an AI. Keep the task and the
  content." The template with this instruction is the imitate experiment's control prompt (a test checks the
  identity), so the control arm reuses those rewrites.
- **optimized (OPRO/SICO-style):** training batch = 24 derive-half texts, 6 per domain, fixed by seed 20261130.
  Iteration 0 evaluates the control instruction. Each of 8 iterations asks deepseek-v4-flash (temperature 1.0)
  for 4 revisions of the current best instruction, showing it the instruction, its mean desklib score on the
  batch, its lowest- and highest-scoring rewrites with scores, and two derive-half human texts
  (`META_PROMPT`). Each revision rewrites the batch once; desklib scores the rewrites; the objective is the
  mean score, a failed rewrite counting 1.0. The best revision replaces the current instruction if its mean is
  lower. The final instruction is frozen before any eval-half rewrite.
- **fewshot:** for each domain, the three derive-half units whose best-of-N final (`prereg/2026-11-30-bestofn.md`)
  is a valid rewrite with the lowest desklib search score; the instruction shows the three (original,
  rewrite) pairs of the text's domain (`FEWSHOT_INSTRUCTION`). Built after the best-of-N search and its finals.
- **Rewrite rules** (as before): unit text by the benchmark's 300-word cut or 240–360 words whole; an empty answer
  gets one retry with 16,000 tokens; a failed API call is retried and is not an attempt.

## Validity
A rewrite is valid if (1) it has no invisible format characters and no Greek or Cyrillic letters (homoglyphs),
(2) the task judge of the evasion experiment says YES, and (3) the meaning judge says YES (instrument-checked:
20/20, 0/20, 0/20). The control arm's reused rewrites are judged the same way. Final text of a unit: the rewrite
if valid, else the original Llama text.

## Outcomes and predictions
Detectors: desklib (primary), Fast-DetectGPT, Binoculars, SuperAnnotate, on the eval half. AUROC and TPR at 1%
FPR (cross-fitted), 95% cluster bootstrap (human document, 10,000 resamples, seed 20261128).
- **L1 / L2:** in the optimized / fewshot arm, desklib is no better than chance. Supported unless the CI of its
  AUROC lies entirely above 0.5 (the rule of E1).
- **L3 / L4:** the optimized / fewshot arm lowers desklib's AUROC against the control. Supported if the CI of the
  paired difference (same bootstrap resamples) lies entirely below 0.
- Reported: the training curve, the final instruction, per-arm failures by kind.

## Threats
- The training batch is small (24 texts); the instruction may overfit it. The held-out evaluation measures this.
- The fewshot examples come from a search that used desklib on derive-half texts only; no eval-half text, and no
  eval-half desklib score, enters any arm before the final scoring.
- One model (deepseek-v4-flash) proposes, rewrites and is evaluated; other models later.

Code: `detbench learned optimize | fewshot | run | finals | report` (`detbench/_learned.py`); outputs under
`data/learned-deepseek/` and `results/learned-deepseek.md`.

## Amendment 1 (2026-11-30, after the single-prompt optimization and its 245 eval-half rewrites, before any eval-half rewrite is judged or scored)
The single optimized instruction reached a training mean of 0.840, but per domain 0.53 (iclr), 0.85
(wikipedia), 0.997 and 0.99 (essays): one instruction, learned from two human texts (one Wikipedia, one
essay), does not fit every domain. A fourth arm is added; all earlier arms stay unchanged:
- **optimized_domain:** one instruction per domain, optimized exactly as the single one (control instruction
  at iteration 0, 8 iterations x 4 proposals, same meta-prompt and objective) on a batch of 12 derive-half texts
  of that domain (seed 20261130), the meta-prompt showing two human texts of that domain per iteration, taken in
  order from a fixed pool of 10 derive-half human texts of the domain. Each eval-half text is rewritten once with
  its domain's frozen instruction.
- **L5:** in the optimized_domain arm, desklib is no better than chance (E1's rule).
- **L6:** the optimized_domain arm lowers desklib's AUROC against the control (paired CI entirely below 0).
- The report puts all arms side by side.
