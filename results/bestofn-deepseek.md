# Sentence-level best-of-N against desklib, rewriter deepseek-v4-flash (prereg/2026-11-30-bestofn.md)

479 Llama 300-word texts against 478 human texts. 7 rewrites per sentence (temperature 1.2), the lowest desklib score kept, up to 2 passes, stop at the human median score.

- Evaded (final desklib <= target, valid): 166/479
- Rewriter calls: 11899, candidates scored: 82761, sentence replacements kept: 10164
- Validity: 605 verdicts, 63 fail the task judge, 63 fail the meaning judge; finals walked back to an earlier text: 42, back to the original: 0
- **B1 (desklib no better than chance): refuted**

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib | 1.000 | 0.652 [0.616, 0.689] | 100.0 | 1.9 [0.8, 4.6] |
| fastdetectgpt (never queried) | 1.000 | 0.501 [0.464, 0.539] | 100.0 | 2.3 [0.8, 4.4] |
| binoculars (never queried) | 1.000 | 0.497 [0.460, 0.535] | 100.0 | 1.3 [0.4, 3.1] |
| superannotate (never queried) | 0.992 | 0.965 [0.954, 0.975] | 83.7 | 47.4 [7.7, 63.5] |
