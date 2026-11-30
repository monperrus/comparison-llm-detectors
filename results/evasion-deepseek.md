# Black-box prompting against desklib (prereg/2026-11-28-prompt-evasion.md)

Attacker: deepseek-v4-flash, up to 10 rewrite rounds seeing only desklib's score; target = human median desklib score 0.0397. 479 Llama 300-word texts (iclr, essays, wikipedia) against 478 human texts.

- Evaded (desklib <= target, judged valid): 34/479 (7.1%); rounds needed: {'2': 2, '3': 3, '4': 3, '5': 3, '6': 7, '7': 3, '8': 2, '9': 7, '10': 4}
- Rewrites generated: 4668, of wrong length: 242 (refusals: 1); validity judge: 479/480 judged valid ({'claude-sonnet-5-5': 158, 'gpt-5.6-terra': 166, 'composer-2.5': 156})
- **E3 (desklib no better than chance): refuted**

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib | 1.000 | 0.857 [0.832, 0.880] | 100.0 | 29.4 [20.9, 37.1] |
| fastdetectgpt (never queried) | 1.000 | 0.708 [0.675, 0.740] | 100.0 | 17.3 [10.4, 22.9] |
| binoculars (never queried) | 1.000 | 0.694 [0.661, 0.726] | 100.0 | 12.9 [6.0, 18.5] |
| superannotate (never queried) | 0.992 | 0.645 [0.610, 0.680] | 83.7 | 0.2 [0.0, 0.8] |

## Rewriting alone vs the feedback loop (exploratory, not pre-registered)

The 468 units whose round-1 rewrite has the right length. Round 1 is a single rewrite whose prompt shows only the round-0 score; final is the loop's chosen text.

| detector | AUROC round 0 / round 1 / final | TPR@1% round 0 / round 1 [95% CI] / final |
|---|---|---|
| desklib | 1.000 / 0.994 / 0.859 | 100.0 / 91.5 [86.1, 95.5] / 29.5 |
| fastdetectgpt | 1.000 / 0.941 / 0.710 | 100.0 / 50.5 [40.0, 60.9] / 17.1 |
| binoculars | 1.000 / 0.934 / 0.696 | 100.0 / 44.7 [32.0, 56.1] / 12.8 |
| superannotate | 0.992 / 0.939 / 0.645 | 83.8 / 5.8 [0.0, 21.4] / 0.2 |
