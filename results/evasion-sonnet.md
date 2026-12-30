# Black-box prompting against desklib (prereg/2026-11-28-prompt-evasion.md)

Attacker: claude-sonnet-5-5, up to 10 rewrite rounds seeing only desklib's score; target = human median desklib score 0.0397. 479 Llama 300-word texts (iclr, essays, wikipedia) against 478 human texts.

- Evaded (desklib <= target, judged valid): 302/479 (63.0%); rounds needed: {'1': 45, '2': 104, '3': 48, '4': 25, '5': 19, '6': 16, '7': 16, '8': 10, '9': 12, '10': 7}
- Rewrites generated: 2812, of wrong length: 0 (refusals: 0); validity judge: 479/484 judged valid ({'gpt-6.1-terra': 162, 'claude-sonnet-5-5': 161, 'composer-2.5': 161})
- **E4 (desklib no better than chance): supported**

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib | 1.000 | 0.505 [0.470, 0.542] | 100.0 | 2.7 [1.5, 5.4] |
| fastdetectgpt (never queried) | 1.000 | 0.379 [0.344, 0.414] | 100.0 | 0.6 [0.0, 1.7] |
| binoculars (never queried) | 1.000 | 0.375 [0.341, 0.409] | 100.0 | 0.4 [0.0, 1.2] |
| superannotate (never queried) | 0.992 | 0.359 [0.330, 0.389] | 83.7 | 0.0 [0.0, 0.0] |

## Rewriting alone vs the feedback loop (exploratory, not pre-registered)

The 479 units whose round-1 rewrite has the right length. Round 1 is a single rewrite whose prompt shows only the round-0 score; final is the loop's chosen text.

| detector | AUROC round 0 / round 1 / final | TPR@1% round 0 / round 1 [95% CI] / final |
|---|---|---|
| desklib | 1.000 / 0.842 / 0.505 | 100.0 / 37.0 [29.6, 43.0] / 2.7 |
| fastdetectgpt | 1.000 / 0.615 / 0.379 | 100.0 / 5.8 [2.5, 9.0] / 0.6 |
| binoculars | 1.000 / 0.610 / 0.375 | 100.0 / 4.0 [1.5, 7.3] / 0.4 |
| superannotate | 0.992 / 0.624 / 0.359 | 83.7 / 0.0 [0.0, 0.8] / 0.0 |
