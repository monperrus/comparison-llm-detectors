# Black-box prompting against desklib (prereg/2026-11-28-prompt-evasion.md)

Attacker: Llama-3.3-70B, up to 10 rewrite rounds seeing only desklib's score; target = human median desklib score 0.0397. 479 Llama 300-word texts (iclr, essays, wikipedia) against 478 human texts.

- Evaded (desklib <= target, judged valid): 0/479 (0.0%); rounds needed: {}
- Rewrites generated: 4790, of wrong length: 0 (refusals: 0); validity judge: 479/503 judged valid ({'claude-sonnet-5-5': 151, 'gpt-5.6-terra': 172, 'composer-2.5': 180})
- **E1 (desklib no better than chance): refuted**

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib | 1.000 | 1.000 [1.000, 1.000] | 100.0 | 100.0 [100.0, 100.0] |
| fastdetectgpt (never queried) | 1.000 | 1.000 [1.000, 1.000] | 100.0 | 100.0 [100.0, 100.0] |
| binoculars (never queried) | 1.000 | 1.000 [1.000, 1.000] | 100.0 | 100.0 [100.0, 100.0] |
| superannotate (never queried) | 0.992 | 0.990 [0.982, 0.997] | 83.7 | 70.8 [0.4, 97.1] |
