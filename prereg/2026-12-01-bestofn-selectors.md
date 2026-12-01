# Pre-registration: best-of-N with another detector as selector, desklib never queried

Committed before any run. Same procedure, rewriter, starting texts and validity as `prereg/2026-11-30-bestofn.md`;
only the detector that scores the candidates changes. Deviations are recorded as dated amendments at the end.

## Question
The best-of-N search with desklib as selector broke desklib's threshold and put the two zero-shot detectors, never
queried, at chance; SuperAnnotate, also never queried, resisted (`results/bestofn-deepseek.md`). Can an attacker
*without* access to desklib break desklib by optimizing against another, free detector?

## Arms (one search each, all 479 starting Llama-3.3-70B 300-word texts)
- **fdg (exp `bestofn-fdg-deepseek`):** selector Fast-DetectGPT (zero-shot, Falcon-7B pair; another family).
- **sa (exp `bestofn-sa-deepseek`):** selector SuperAnnotate (supervised classifier, like desklib).
- The desklib-selector search (`bestofn-deepseek`) stays as the reference arm.

## Procedure (as B1, with the selector in desklib's place)
- deepseek-v4-flash (`azure/deepseek-flash`) proposes 7 rewrites of each sentence in context (temperature 1.2,
  `SENTENCE_PROMPT`; it never sees a score); the selector scores the whole text with each candidate in place; the
  lowest-scoring candidate replaces the sentence if its score is strictly lower; up to 2 passes; a text stops
  when its selector score is at or below the selector's target.
- **Target of a selector:** the median of its score over the 478 primary human units (benchmark scores,
  `data/scores-gpu.jsonl`): Fast-DetectGPT 0.4014, SuperAnnotate 0.0367 (desklib: 0.0397). Starting score: the
  selector's benchmark score of the original text (no original is at or below its target).
- Candidates: 240–360 words; the search's state is resumable; the selector of an exp is stored in its
  `config.json` and a resume with another selector is refused.

## Validity
As B1: task judge AND meaning judge on the trajectory, walking back from the last text to the last valid one
(the original if none). An empty or unparsable judge answer is asked again, up to 3 times.

## Outcomes and predictions
Detectors: desklib (never queried in these arms), Fast-DetectGPT, Binoculars, SuperAnnotate, on all 479 finals
against the 478 primary human units. AUROC and TPR at 1% FPR (cross-fitted), 95% cluster bootstrap (human
document, 10,000 resamples, seed 20261128).
- **S1:** in the fdg arm, desklib is no better than chance. Supported unless the CI of its AUROC lies entirely
  above 0.5 (the rule of E1).
- **S2:** the same in the sa arm.
- Reported: each selector's own AUROC and TPR (the attacked detector), the other detectors, the number of finals
  at or below the selector's target, and all three selector arms side by side.

## Threats
- Fast-DetectGPT and Binoculars share the Falcon-7B pair: an fdg search is expected to move Binoculars with it;
  it is reported, not a hypothesis.
- One rewriter (deepseek-v4-flash); one run per arm.

Code: `detbench bestofn run --selector fastdetectgpt|superannotate --exp E`, `finals`, `report`
(`detbench/_bestofn.py`); outputs under `data/<exp>/` and `results/<exp>.md`.
