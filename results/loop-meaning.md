# Do the feedback loops keep the content of the text? (exploratory)

Not pre-registered. The loops' own validity judge asks only whether a text does its writing task. Here the meaning judge of the best-of-N experiments compares each final text with its starting text: same position, claims, facts, examples and reasoning, nothing dropped or invented. Judge check on the current models: faithful paraphrases 20/20 YES, altered 0/20, other document 0/20.

| attacker | content kept | evaded | evaded and content kept | desklib on the kept texts: AUROC [95% CI] / TPR@1% [95% CI] |
|---|---|---|---|---|
| gpt-5.6-terra | 73/479 | 65/479 | 9/479 | 0.887 [0.829, 0.937] / 61.7 [48.3, 73.5] |
| deepseek-v4-flash | 100/479 | 34/479 | 4/479 | 0.893 [0.856, 0.927] / 39.9 [27.9, 53.4] |
| claude-sonnet-5-5 | 74/479 | 302/479 | 45/479 | 0.527 [0.462, 0.591] / 1.2 [0.0, 5.5] |

Content kept, by domain and by judge model. The judge models agree on the check's easy items but not on these texts, so the shares above depend on the judge; for each of them, kept texts are a minority:

- gpt-5.6-terra: essay_native 21/119, essay_nonnative 33/120, iclr 12/120, wikipedia 7/120; claude-sonnet-5-5 56/163, composer-2.5 17/162, gpt-6.1-terra 0/154
- deepseek-v4-flash: essay_native 28/119, essay_nonnative 38/120, iclr 17/120, wikipedia 17/120; claude-sonnet-5-5 70/159, composer-2.5 30/156, gpt-6.1-terra 0/164
- claude-sonnet-5-5: essay_native 21/119, essay_nonnative 39/120, iclr 11/120, wikipedia 3/120; claude-sonnet-5-5 50/159, composer-2.5 24/161, gpt-6.1-terra 0/159
