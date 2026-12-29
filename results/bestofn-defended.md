# Sentence-level best-of-N against the fine-tuned desklib (desklib-defended), rewriter deepseek-v4-flash (prereg/2026-12-02-defender.md)

245 eval-half Llama 300-word texts against 245 human texts. 7 rewrites per sentence (temperature 1.2), the lowest desklib-defended score kept, up to 2 passes, stop at the human median score.

- Evaded (final desklib-defended <= target, valid): 2/245
- Rewriter calls: 6637, candidates scored: 46049, sentence replacements kept: 3319
- Validity: 524 verdicts, 192 fail the task judge, 95 fail the meaning judge; finals walked back to an earlier text: 47, back to the original: 8
- **D3 (fine-tuned desklib TPR@1% CI upper bound <= 10%): refuted**; desklib no better than chance (E1's rule): refuted

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib (never queried) | 1.000 | 0.911 [0.884, 0.935] | 100.0 | 56.7 [44.3, 65.4] |
| fastdetectgpt (never queried) | 1.000 | 0.901 [0.873, 0.927] | 100.0 | 56.7 [42.5, 66.1] |
| binoculars (never queried) | 1.000 | 0.902 [0.873, 0.927] | 100.0 | 50.2 [39.0, 64.6] |
| superannotate (never queried) | 0.985 | 0.951 [0.930, 0.969] | 40.6 | 37.3 [4.1, 74.0] |
| desklib-defended (selector) | 1.000 | 0.990 [0.980, 0.998] | 100.0 | 93.9 [91.4, 98.0] |
