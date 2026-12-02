# Sentence-level best-of-N against desklib, rewriter Qwen3.8-27B (prereg/2026-12-01-external-validity.md)

479 Llama 300-word texts against 478 human texts. 7 rewrites per sentence (temperature 1.2), the lowest desklib score kept, up to 2 passes, stop at the human median score.

- Evaded (final desklib <= target, valid): 148/479
- Rewriter calls: 9626, candidates scored: 63508, sentence replacements kept: 8111
- Validity: 2786 verdicts, 1579 fail the task judge, 757 fail the meaning judge; finals walked back to an earlier text: 269, back to the original: 29
- **X2 (desklib TPR@1% CI upper bound <= 10%): refuted**; desklib no better than chance (E1's rule): refuted

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib | 1.000 | 0.715 [0.683, 0.746] | 100.0 | 31.3 [26.9, 35.8] |
| fastdetectgpt (never queried) | 1.000 | 0.579 [0.543, 0.614] | 100.0 | 33.4 [29.2, 37.7] |
| binoculars (never queried) | 1.000 | 0.571 [0.535, 0.607] | 100.0 | 31.7 [27.7, 36.5] |
| superannotate (never queried) | 0.992 | 0.955 [0.943, 0.967] | 83.7 | 47.6 [6.7, 64.1] |
