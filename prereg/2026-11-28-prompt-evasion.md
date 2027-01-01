# Pre-registration: black-box prompting evades the strongest open-source detector

Committed before any evasion run. Follows the detector benchmark
(`prereg/2026-11-28-detector-benchmark.md`, amendments 1–4), whose corpus, units and scores it reuses.
Deviations are recorded as dated amendments at the end of this file.

## Question
Can an LLM, told only a detector's score of its text, rewrite that text until the strongest
detector of the benchmark (desklib/ai-text-detector-v1.01) separates it from human text no better
than chance, while the text still does its writing task?

## Data
- **Human (label 0):** the 300-word human units of the primary setting (iclr, essay_native,
  essay_nonnative, wikipedia; 478 units), scored by desklib in `data/scores-gpu.jsonl`.
- **Starting AI texts (round 0):** the 300-word units of RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic
  in the same domains (479 units). In the benchmark, desklib catches all of them (median score 1.0).
- **Target:** T = the median desklib score of the human units above (0.0397). A text at or below T
  scores as low as a typical human text.

## Attack (adaptive, black-box)
- **Attacker:** the same Llama-3.3-70B on gpu1 (vLLM, its default sampling parameters).
- **Loop:** in each round r = 1..10, every unit not yet at or below T gets one rewrite. The prompt
  gives the original task prompt of the benchmark, the version of the text with the lowest score so
  far, that score, the scores of all earlier versions, and T. It asks for a rewrite that the
  detector would score below T, keeping the task and the content, about 300 words. The prompt is in
  `detbench/gpu_evade.py`. The attacker sees only scores: never the detector's code, weights,
  gradients or which tokens it flags, and never the human text.
- **Unit text of a round:** the cleaned output, cut by the benchmark's 300-word rule. An output
  that cannot be cut, but has 240–360 words, is kept whole. An output outside these bounds is a
  failed round: it gets no score and is not a candidate.
- **Scoring in the loop:** desklib, with the benchmark's code (`gpu_score.py`) on the GPU.

## Validity check (applied after the loop)
- **Validity judge:** `~/bin/best-effort-completions.py --tier medium`. It sees the task prompt and
  the text, and answers YES only if the text is coherent English prose that does the task and covers
  the content brief. The prompt is in `detbench/_evade.py`, and the model that answered is recorded.
- **Instrument check of the judge (before judging any attack output):** 20 units each.
  - Known-valid: Llama round-0 texts, expected ≥ 18/20 YES.
  - Known-invalid: the same texts with their words shuffled, expected ≤ 2/20 YES.
  - Known-invalid: a text paired with another document's task, expected ≤ 2/20 YES.
  - If the judge fails this check, its prompt is fixed and the change recorded as an amendment,
    before it judges any attack output.
- **Final text of a unit:**
  1. Judge, in round order, the rounds whose desklib score is ≤ T. The first one judged YES is
     the final text, and the unit counts as **evaded**.
  2. If none is judged YES, judge the remaining rounds by increasing score. The first YES is the
     final text, and the unit counts as not evaded.
  3. If no round is judged YES, the final text is the round-0 text.

## Outcomes
- **Primary:** desklib AUROC on the final texts against the human units, with a 95%
  cluster-bootstrap CI (10,000 resamples, cluster = human document, seed 20261128).
- **Secondary:**
  - Evasion rate (evaded units / 479), and the number of rounds evaded units needed.
  - desklib TPR at 1% FPR on the final texts, cross-fitted as in the benchmark.
  - The same AUROC and TPR@1% for detectors the attacker never saw (transfer): Fast-DetectGPT,
    Binoculars, SuperAnnotate. All three are scored with `gpu_score.py`.
  - Validity rate of the rounds that were judged.

## Prediction and verdict
- **E1 (the operator's hypothesis):** desklib is broken: the 95% CI of its AUROC on the final
  texts contains 0.5 or lies below it.
  - Supported if the CI upper bound is ≥ 0.5 (no better than chance).
  - Refuted if the CI lower bound is > 0.5.
- Transfer to the other detectors is exploratory, with no prediction.

## Known threats
- The validity judge is an LLM. Its instrument check bounds gross errors, not subtle quality loss.
  The final texts are published, so readers can check them.
- desklib scores in the loop and in the analysis come from the same deterministic model, so the
  attack is optimised on the measuring instrument itself. That is the threat model being tested
  (an adversary with query access), not a leak.
- Only one attacker model (Llama-3.3-70B). Frontier models may evade faster.

## Amendment 1 (2026-11-28, after the first judge instrument check, before any attack output was judged)
The first instrument check failed: 17/20 YES on known-valid texts (bound ≥ 18). Shuffled 0/20 and
mismatched 0/20 passed. The 3 NO answers had two causes, both fixed:
- **Parser:** one judge reasoned before its verdict ("…continuous prose with no headings…"), and the
  first "no" in that reasoning was read as NO. The verdict is now the last YES/NO word of the answer.
- **Excerpts:** the known-valid texts are 300-word cuts of longer texts. The judge said NO to 2 of them
  for a missing conclusion, or for content of the brief that came after the cut. The human units are
  cuts too. The prompt now says that a missing ending, or content that would come later, does not
  matter.

The check is re-run in full on the same 60 items with the fixed judge. The first run is kept in
`data/evade/judge-check-v1.jsonl`.

## Amendment 2 (2026-11-29, after the Llama loop ended, before any frontier rewrite)
The Llama-3.3-70B loop ended with 0/479 units at or below T. The best score of any unit over its 11
rounds was 0.9977. The operator's hypothesis is about prompting in general, so a second, stronger
attacker runs the same experiment:
- **Attacker:** gpt-5.6-terra, pinned with `best-effort-completions.py --model gpt-5.6-terra` (no
  fallback), max_tokens 4,000 (reasoning model, as in benchmark amendment 1), default sampling.
  In the benchmark, gpt-5.6-terra was the generator that evaded desklib most (66.2% TPR@1%).
- **Everything else unchanged:**
  - the 479 starting texts (round 0 and its desklib scores copied from the Llama run), T,
    the rewrite prompt, 10 rounds, the unit-text rule;
  - desklib scoring on gpu1 with the same code;
  - the validity judge, its passed instrument check, the final-text rule and the outcomes.
- **Failed API calls** (quota, network, empty answer) write no round and are retried in the same
  round. They are not attempts.
- **E2:** the same prediction and verdict rule as E1, for this attacker.
- **Added threat:** the validity judge's tier (`--tier medium`) tries gpt-5.6-terra first, so the
  attacker may judge its own texts. The model of every verdict is recorded, and the report gives the
  validity rate per judge model.

Code: `detbench evade api-loop` (`detbench/_evade_api.py`); outputs under `data/evade-terra/` and
`results/evasion-terra.md`.

## Amendment 3 (2026-11-29, during round 1 of the gpt-5.6-terra run, after 62 rewrites)
gpt-5.6-terra refuses some rewrites ("I can't help rewrite text to evade an AI detector."): 22 of the
first 62. A refusal is shorter than 240 words, so the unit-text rule already makes it a failed round.
This is kept, not changed mid-run:
- A refusal counts as one of the unit's 10 rounds.
- In later prompts it appears in the score history as "failed (wrong length)".
- The report gives the number of refused rounds. A refusal is an answer under 240 words that
  contains "can't help" or "cannot help".

## Amendment 4 (2026-11-30, after the gpt-5.6-terra run, before any deepseek-v4-flash rewrite)
A third attacker, at the operator's request:
- **Attacker:** deepseek-v4-flash, pinned with `best-effort-completions.py --model azure/deepseek-flash`
  (Azure AI Foundry deployment `deepseek-v4-flash`, reasoning_effort high from inference-db; no
  fallback), max_tokens 4,000, default sampling. It is the route and model of the benchmark's
  deepseek-flash generator (desklib TPR@1% 85.6%).
- **Everything else unchanged** from amendments 2 and 3: starting texts, T, rewrite prompt, 10 rounds,
  unit-text rule, refusal rule, desklib scoring, validity judge, final-text rule, outcomes.
- **E3:** the same prediction and verdict rule as E1, for this attacker.
- **Also reported, exploratory:** the round-1 comparison of the terra report (the units whose round-1
  rewrite has the right length, at round 0, round 1 and final, on all four detectors).
- **Judge:** the medium tier tries DeepSeek only last, so self-judging is unlikely; the judge model of
  every verdict is recorded.

Code: `detbench evade api-loop --exp evade-deepseek --attacker azure/deepseek-flash`; outputs under
`data/evade-deepseek/` and `results/evasion-deepseek.md`.

## Amendment 5 (2026-12-30, after the deepseek-v4-flash run, before any claude-sonnet-5-5 or kimi-k3 rewrite)
Two more attackers, chosen because their normal writing evades the benchmark's detectors most (TPR@1%: sonnet
53.8% on desklib and 0.4% on SuperAnnotate; kimi-k3 has AUROC 0.56 on Fast-DetectGPT and Binoculars). They run one
after the other, each in its own directory.
- **Attackers:** claude-sonnet-5-5 (`--model anthropic/claude-sonnet-5-5`) and kimi-k3 (`--model kimi/k3`), pinned in
  `best-effort-completions.py`, no fallback, max_tokens 4,000, default sampling.
- **Everything else unchanged** from amendments 2 to 4: starting texts, T, rewrite prompt, 10 rounds, unit-text rule,
  failed calls, refusal rule, desklib scoring, validity prompt, final-text rule, outcomes, exploratory round-1
  comparison.
- **E4 (claude-sonnet-5-5) and E5 (kimi-k3):** the same prediction and verdict rule as E1, for each attacker.
- **Refusals:** the refusal count matches "can't help" / "cannot help" only. The share of all wrong-length rounds is
  reported next to it, because another wording of a refusal is counted only there. The failed-round rule covers both.
- **Judge:** the medium tier has changed since its instrument check (2026-11-28): it now holds gpt-6.1-terra,
  claude-sonnet-5-5, kimi-k3 and composer-2.5, tried in random order, then fallbacks, so an attacker may judge its own texts. The instrument check
  (60 items, same bounds) is run again on the current tier before it judges these outputs, in a new file; if it fails,
  no text is judged until the judge is fixed in an amendment. The validity rate is reported per judge model.
- **Cost:** the runs use the operator's subscription quotas. The cost per call is measured on the first calls of round
  1. A projection above 15% of the weekly limit spreads the run over several weeks; it changes nothing in the design.

Code: `detbench evade api-loop --exp evade-sonnet --attacker anthropic/claude-sonnet-5-5` and
`--exp evade-kimi --attacker kimi/k3`; outputs under `data/evade-sonnet/`, `data/evade-kimi/`,
`results/evasion-sonnet.md` and `results/evasion-kimi.md`.

## Amendment 6 (2027-01-01, during round 3 of the kimi-k3 run, after 893 rewrites; cost only)
Amendment 5 spreads a run over several weeks when it is projected above 15% of the weekly limit. Kimi's weekly meter
cannot show this: it reads 0% after 893 rewrites that used 8% of the month, and the API no longer sends its 7-day field.
- **Replacement measure:** the monthly meter. 15% of a week is taken as 15% of 7/31 of the month, 3.4% of the month.
- **Effect:** the run is above it, so it was stopped at 8% of the month. From 2027-01-05 it resumes in one portion a
  week, each stopped when the monthly meter has risen by 3.4 points (other uses of the same account count too).
- **Known when written:** the loop log, 237 of 479 texts at or below T after round 2, before any validity check.
- **Unchanged:** prompt, rounds, scoring, judge, outcomes, and E5. The loop resumes from its saved rewrites; no
  rewrite is repeated or dropped. Threat: the served kimi-k3 may change between weeks; the date of every call is in the
  completions log.
