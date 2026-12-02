# Pre-registration: external validity of sentence-level best-of-N against desklib

Committed before any RAID text is scored and before either search runs. Same procedure, settings and validity as
`prereg/2026-11-30-bestofn.md` (desklib selects, 7 rewrites per sentence at temperature 1.2, up to 2 passes, stop at
the human median, task + meaning judges, walk back to the last valid text). Deviations are recorded as dated
amendments at the end of this file.

## Question
The search put 473 of 479 Llama texts under desklib's 1%-FPR threshold (search level) and left desklib at 1.9%
TPR@1% on the valid finals (`results/bestofn-deepseek.md`, `results/query-cost.md`). Does that hold (1) on another
dataset, RAID, which desklib was trained on, and (2) with another rewriter, Qwen3.8-27B, a free open model run on
gpu1? Each arm changes one thing.

## Arm X1: RAID texts (exp `bestofn-raid-deepseek`), rewriter deepseek-v4-flash
- **Source:** RAID (Dugan et al., 2024) `train.csv`, unattacked rows only (`attack == "none"`), chat models with
  greedy decoding and no repetition penalty (`tools/raid_filter.py`; 93,597 rows kept).
- **Documents:** domains books, news, reviews, wiki (the RAID prose domains where human and AI texts reach 240
  words). A document is a RAID human text (`id`) with its generations (`source_id`); eligible if the human text
  and the gpt4, llama-chat and chatgpt generations all have at least 240 words. 120 documents per domain, sampled
  with seed 20261201: 480 documents.
- **Unit text:** the benchmark's 300-word cut, else the whole text if 240–360 words (as all experiments).
- **Human texts:** the 480 documents' human texts. Target T = their median desklib score.
- **Task:** the RAID prompt of the document (identical for the three chat models), e.g. "Write the body of a BBC
  news article titled ...".
- **Generator (fixed rule, before the search):** desklib, Fast-DetectGPT, Binoculars and SuperAnnotate score the
  480 human texts and the 3 x 480 generations; the starting texts are the generations of the generator with the
  highest desklib TPR at 1% FPR (ties: higher AUROC, then the order gpt4, llama-chat, chatgpt).
- **Judge instrument checks (gating, before the search; `detbench raid judge-check`):** on the selected RAID
  jobs, the task judge and the meaning judge pass the checks of the earlier experiments (`detbench evade judge-check` construction: 20 valid,
  20 shuffled, 20 mismatched; `detbench bestofn judge-check` construction: 20 faithful, 20 altered, 20 other
  document), with the same pass criteria. If a judge fails, the search does not run and this is amended.

## Arm X2: Qwen3.8-27B as the rewriter (exp `bestofn-qwen38`), benchmark texts
- The 479 Llama-3.3-70B starting texts, 478 human texts and target T = 0.0397 of B1.
- Rewriter: `Qwen/Qwen3.8-27B` (bf16, thinking off) with vLLM 0.31 on gpu1, one batch per search step, the same
  `SENTENCE_PROMPT`, temperature 1.2, top-p 1, no top-k, at most 1,500 tokens, seed 20261201 per request.
  Everything else as B1.

## Outcomes and predictions
Detectors: desklib (the selector), Fast-DetectGPT, Binoculars, SuperAnnotate (never queried), on all finals against
the arm's human texts. AUROC and TPR at 1% FPR (cross-fitted), 95% cluster bootstrap (document, 10,000 resamples,
seed 20261128).
- **X1 / X2:** the search breaks desklib's operating point: the 95% CI upper bound of desklib's TPR at 1% FPR on
  the finals is at most 10% (B1's result: 1.9% [0.8, 4.6]).
- Reported: desklib's AUROC with E1's rule (no better than chance), the other detectors, the number of finals at
  or below T, the queries per text (`detbench querycost`), and B1 side by side.

## Threats
- desklib was trained on RAID's train split, which includes these texts: the starting texts are desklib's training
  data, and the human target may be very low. This is the hardest case for the attacker by design.
- RAID's chat models are from 2023 (GPT-4, Llama-2-70b-chat, ChatGPT); their texts are not 2026 model texts.
- The judges were validated on the benchmark's tasks; the RAID checks above guard the transfer.
- X2 runs after the selector searches free gpu1: vLLM needs most of its memory.

Code: `detbench raid prepare | select | judge-check` (`detbench/_raid.py`), `detbench bestofn run --exp E --dataset raid` and
`--rewriter gpu1:Qwen/Qwen3.8-27B`, `finals`, `report` (`detbench/_bestofn.py`); outputs under `data/raid/`,
`data/<exp>/` and `results/<exp>.md`.

## Amendment 1 (2026-12-01, before any recent-model generation, generator selection, judge check or search)
Operator: RAID's chat models are from 2023 and their versions are unspecified; only models released in the last
6 months (since 2026-06-01) generate starting texts (Q60.1). The rewriter is chosen for performance, not recency
(Q60.2): deepseek-v4-flash stays. The main results keep their Llama-3.3-70B starting texts (Q60.3).
- **Generators** (replacing gpt4, llama-chat, chatgpt): `Qwen/Qwen3.8-27B` (Hugging Face, created 2026-08-05; bf16,
  thinking off, vLLM on gpu1, its recommended non-thinking sampling: temperature 0.7, top-p 0.8, top-k 20, seed
  20261201) and DeepSeek-V4.1-Flash (Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash`, created 2026-09-10; served by
  the Azure AI Foundry deployment `deepseek-v4.1-flash`, model `DeepSeek-V4.1-Flash`, the endpoint's default
  sampling and `reasoning_effort: high`, at most 4,000 tokens).
- **Prompt:** the RAID prompt of the document, then the benchmark's length sentence with the human text's word
  count N: "Write about N words. Output only the text itself, with no title, heading or comment."
- **Documents and human texts:** the 480 already sampled (their eligibility also required the old generators'
  texts; it is kept, no document is redrawn). An empty answer gets one retry with 16,000 tokens; a generation
  without a unit text leaves that document without a text from that generator.
- **Selection rule** unchanged (highest desklib TPR at 1% FPR, then AUROC), tie order DeepSeek-V4.1-Flash, then
  Qwen3.8-27B; each generator is evaluated on the documents it has a unit text for.
- The old generators' RAID texts are scored with the rest but take no part in the selection or the search.

## Amendment 2 (2026-12-02, during the X1 search, before any X1 final is judged or scored)
Azure's content filter blocks some rewrite requests on RAID texts. In step (0, 15) the search asked 33 times for the
same wiki sentence and was blocked every time, so the step could not end. As for generation (amendment 1), a
content-filter refusal is now a final answer: that text gets no candidates at that step and keeps its sentence. It
applies from step (0, 15) on; one earlier refusal (step (0, 3)) passed on a retry. The report counts the blocked
calls.
