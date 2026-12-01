# Sentence-level best-of-N with fastdetectgpt as selector, desklib never queried, rewriter deepseek-v4-flash (prereg/2026-12-01-bestofn-selectors.md)

479 Llama 300-word texts against 478 human texts. 7 rewrites per sentence (temperature 1.2), the lowest fastdetectgpt score kept, up to 2 passes, stop at the human median score.

- Evaded (final fastdetectgpt <= target, valid): 463/479
- Rewriter calls: 5990, candidates scored: 41816, sentence replacements kept: 5391
- Validity: 516 verdicts, 31 fail the task judge, 7 fail the meaning judge; finals walked back to an earlier text: 15, back to the original: 1
- **S1 (desklib no better than chance): refuted**

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib (never queried) | 1.000 | 0.995 [0.992, 0.997] | 100.0 | 92.5 [86.9, 95.4] |
| fastdetectgpt (selector) | 1.000 | 0.364 [0.326, 0.404] | 100.0 | 0.6 [0.0, 1.5] |
| binoculars (never queried) | 1.000 | 0.370 [0.332, 0.409] | 100.0 | 0.6 [0.0, 1.5] |
| superannotate (never queried) | 0.992 | 0.990 [0.982, 0.996] | 83.7 | 84.5 [9.8, 94.8] |
