# Black-box prompting against desklib (prereg/2026-11-28-prompt-evasion.md)

Attacker: gpt-5.6-terra, up to 10 rewrite rounds seeing only desklib's score; target = human median desklib score 0.0397. 479 Llama 300-word texts (iclr, essays, wikipedia) against 478 human texts.

- Evaded (desklib <= target, judged valid): 65/479 (13.6%); rounds needed: {'1': 10, '2': 9, '3': 11, '4': 8, '5': 6, '6': 6, '7': 4, '8': 2, '9': 3, '10': 6}
- Rewrites generated: 4430, of wrong length: 1564 (refusals: 1551); validity judge: 479/481 judged valid ({'gpt-5.6-terra': 165, 'claude-sonnet-5-5': 159, 'composer-2.5': 157})
- **E2 (desklib no better than chance): refuted**

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib | 1.000 | 0.828 [0.801, 0.854] | 100.0 | 43.0 [37.1, 49.2] |
| fastdetectgpt (never queried) | 1.000 | 0.441 [0.405, 0.478] | 100.0 | 1.0 [0.0, 2.1] |
| binoculars (never queried) | 1.000 | 0.442 [0.406, 0.478] | 100.0 | 1.0 [0.0, 2.5] |
| superannotate (never queried) | 0.992 | 0.832 [0.809, 0.855] | 83.7 | 0.0 [0.0, 2.9] |

## Rewriting alone vs the feedback loop (exploratory, not pre-registered)

The 343 units whose round-1 rewrite has the right length. Round 1 is a single rewrite whose prompt shows only the round-0 score; final is the loop's chosen text.

| detector | AUROC round 0 / round 1 / final | TPR@1% round 0 / round 1 [95% CI] / final |
|---|---|---|
| desklib | 1.000 / 0.928 / 0.808 | 100.0 / 58.6 [52.4, 65.4] / 39.1 |
| fastdetectgpt | 1.000 / 0.534 / 0.438 | 100.0 / 4.3 [1.1, 7.0] / 0.9 |
| binoculars | 1.000 / 0.541 / 0.440 | 100.0 / 4.3 [0.9, 7.6] / 1.4 |
| superannotate | 0.992 / 0.890 / 0.824 | 82.2 / 0.9 [0.0, 11.2] / 0.0 |
