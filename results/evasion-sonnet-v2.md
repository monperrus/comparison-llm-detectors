# claude-sonnet-5-5's feedback loop against the retrained desklib (prereg/2026-12-30-defender-v2.md, arm c2)

v2: desklib fine-tuned on best-of-N texts and on this loop's earlier texts ([defender-v2](defender-v2.md)). Up to 10 rewrite rounds seeing v2's score; target = v2's human median 0.0000145. 245 eval-half Llama 300-word texts against 245 human texts.

- Evaded (v2 <= target, judged valid): 0/245; rounds needed: {}
- Rewrites: 2450, of wrong length: 0 (refusals: 0); scored rounds whose score was shown as 1 (at 7 decimals): 0/2450
- Validity judge: 245/246 judged valid ({'claude-sonnet-5-5': [74, 74], 'composer-2.5': [95, 96], 'gpt-6.1-terra': [76, 76]})
- **H2 (v2's TPR@1% CI upper bound <= 10%): refuted**; v2 resists the attacker it was trained on, at this budget

| detector | AUROC [95% CI] | TPR@1% [95% CI] |
|---|---|---|
| desklib v2 | 0.995 [0.990, 0.999] | 96.3 [93.4, 98.4] |
| desklib (never queried) | 0.552 [0.503, 0.602] | 7.8 [3.3, 12.7] |
| fastdetectgpt (never queried) | 0.422 [0.376, 0.469] | 3.7 [0.8, 6.9] |
| binoculars (never queried) | 0.421 [0.375, 0.468] | 2.5 [0.4, 5.7] |
| superannotate (never queried) | 0.360 [0.320, 0.399] | 0.0 [0.0, 1.2] |
