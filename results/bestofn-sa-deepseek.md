# Sentence-level best-of-N with superannotate as selector, desklib never queried, rewriter deepseek-v4-flash (prereg/2026-12-01-bestofn-selectors.md)

479 Llama 300-word texts against 478 human texts. 7 rewrites per sentence (temperature 1.2), the lowest superannotate score kept, up to 2 passes, stop at the human median score.

- Evaded (final superannotate <= target, valid): 23/479
- Rewriter calls: 12817, candidates scored: 89552, sentence replacements kept: 7256
- Validity: 519 verdicts, 12 fail the task judge, 28 fail the meaning judge; finals walked back to an earlier text: 21, back to the original: 0
- **S2 (desklib no better than chance): refuted**

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib (never queried) | 1.000 | 0.987 [0.981, 0.992] | 100.0 | 87.7 [83.5, 91.3] |
| fastdetectgpt (never queried) | 1.000 | 0.849 [0.824, 0.873] | 100.0 | 47.6 [39.4, 54.4] |
| binoculars (never queried) | 1.000 | 0.850 [0.825, 0.874] | 100.0 | 45.5 [37.6, 53.7] |
| superannotate (selector) | 0.992 | 0.920 [0.902, 0.937] | 83.7 | 8.6 [0.0, 42.1] |
