# Sentence-level best-of-N against the fine-tuned desklib's logit (desklib-defended-logit), rewriter deepseek-v4-flash (prereg/2026-12-29-defended-logit.md)

245 eval-half Llama 300-word texts against 245 human texts. 7 rewrites per sentence (temperature 1.2), the lowest desklib-defended-logit score kept, up to 2 passes, stop at the human median score.

- Evaded (final desklib-defended-logit <= target, valid): 2/245
- Rewriter calls: 6661, candidates scored: 45920, sentence replacements kept: 4851
- Validity: 509 verdicts, 148 fail the task judge, 116 fail the meaning judge; finals walked back to an earlier text: 59, back to the original: 0
- **L1 (fine-tuned desklib TPR@1% CI upper bound <= 10%): refuted**; desklib no better than chance (E1's rule): refuted

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib (never queried) | 1.000 | 0.887 [0.857, 0.915] | 100.0 | 40.8 [24.5, 48.4] |
| fastdetectgpt (never queried) | 1.000 | 0.790 [0.749, 0.829] | 100.0 | 29.0 [19.1, 39.4] |
| binoculars (never queried) | 1.000 | 0.792 [0.750, 0.830] | 100.0 | 24.9 [15.9, 35.4] |
| superannotate (never queried) | 0.985 | 0.939 [0.916, 0.960] | 40.6 | 34.0 [4.9, 67.9] |
| desklib-defended-logit (selector) | 1.000 | 0.991 [0.983, 0.997] | 100.0 | 95.1 [90.6, 97.6] |
