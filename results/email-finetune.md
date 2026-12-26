# desklib fine-tuned on emails

Pre-registered in `prereg/2026-12-22-email-finetune.md`. Percent of emails flagged, 95% bootstrap CI by brief (AI) or sender (human). The human mails are private: aggregates only.

Human mails: 878 train (to 2020), 250 validation (2021), 343 test (2022). AI emails: 788 train, 794 test, 160 polish. The 1% threshold rests on 2 of the 250 validation mails.

Verdict of the [read] rule: **GO**. E1 supported, E2 supported, E3 refuted.

| | A0 released, benchmark threshold | A1 released, 2021 threshold | A2 fine-tuned, 2021 threshold |
|---|---|---|---|
| false alarms, 2022 human mail | 1.2 [0.3, 2.3] | 1.5 [0.3, 2.9] | 0.6 [0.0, 1.5] |
| test-only generators | 15.7 [10.3, 21.7] | 22.3 [16.3, 28.7] | 99.7 [99.0, 100.0] |
| training generators, new briefs | 20.0 [15.4, 25.2] | 23.7 [18.4, 29.3] | 99.6 [99.0, 100.0] |
| polished human-style drafts | 1.2 [0.0, 3.1] | 5.6 [1.2, 11.9] | 100.0 [100.0, 100.0] |
| 40 pilot emails | 20.0 [7.5, 32.5] | 12.5 [2.5, 22.5] | 100.0 [100.0, 100.0] |
| AUROC, test-only generators | 0.702 | 0.702 | 1.000 |
| AUROC, polish | 0.803 | 0.803 | 0.999 |
| test-only, threshold at 5% FPR | - | 37.3 | 100.0 |
| false alarms, threshold at 5% FPR | - | 7.6 | 4.7 |
| recent applications flagged (author unknown) | 5 of 69 | 5 of 69 | 43 of 69 |
| benchmark texts (300 words): TPR at 1% FPR | 80.8 | 80.8 | 93.0 |
| benchmark texts: AUROC | 0.964 | 0.964 | 0.998 |

## By generator

| | A0 released, benchmark threshold | A1 released, 2021 threshold | A2 fine-tuned, 2021 threshold |
|---|---|---|---|
| gpt-5.6-luna (n=100) | 18.0 [11.0, 26.0] | 25.0 [17.0, 34.0] | 100.0 [100.0, 100.0] |
| gpt-5.6-terra (n=100) | 13.0 [7.0, 20.0] | 18.0 [11.0, 26.0] | 100.0 [100.0, 100.0] |
| claude-sonnet-5-5 (n=100) | 12.0 [6.0, 19.0] | 12.0 [6.0, 19.0] | 99.0 [97.0, 100.0] |
| composer-2.5 (n=100) | 7.0 [3.0, 12.0] | 9.0 [4.0, 15.0] | 99.0 [97.0, 100.0] |
| azure/deepseek-flash (n=94) | 52.1 [42.6, 61.7] | 56.4 [46.8, 66.0] | 100.0 [100.0, 100.0] |
| gpt-6.1-sol (n=100) | 21.0 [13.0, 29.0] | 33.0 [24.0, 42.0] | 100.0 [100.0, 100.0] |
| claude-opus-5-5 (n=100) | 13.0 [7.0, 20.0] | 18.0 [11.0, 26.0] | 99.0 [97.0, 100.0] |
| kimi-k3 (n=100) | 13.0 [7.0, 20.0] | 16.0 [9.0, 23.0] | 100.0 [100.0, 100.0] |

## By genre (test-only generators)

| | A0 released, benchmark threshold | A1 released, 2021 threshold | A2 fine-tuned, 2021 threshold |
|---|---|---|---|
| application (n=54) | 5.6 [0.0, 11.1] | 7.4 [1.9, 14.8] | 100.0 [100.0, 100.0] |
| review (n=30) | 30.0 [6.7, 53.3] | 33.3 [10.0, 56.7] | 100.0 [100.0, 100.0] |
| event (n=33) | 9.1 [0.0, 24.2] | 12.1 [0.0, 30.3] | 100.0 [100.0, 100.0] |
| teaching (n=21) | 14.3 [4.8, 28.6] | 23.8 [0.0, 52.4] | 100.0 [100.0, 100.0] |
| meeting (n=27) | 18.5 [0.0, 44.4] | 18.5 [0.0, 44.4] | 100.0 [100.0, 100.0] |
| research (n=21) | 9.5 [0.0, 19.0] | 14.3 [0.0, 33.3] | 100.0 [100.0, 100.0] |
| commercial (n=21) | 0.0 [0.0, 0.0] | 9.5 [0.0, 28.6] | 100.0 [100.0, 100.0] |
| admin (n=18) | 0.0 [0.0, 0.0] | 22.2 [5.6, 44.4] | 100.0 [100.0, 100.0] |
| notice (n=69) | 27.5 [13.0, 43.5] | 37.7 [23.2, 52.2] | 98.6 [95.7, 100.0] |
| software (n=6) | 50.0 [33.3, 66.7] | 66.7 [66.7, 66.7] | 100.0 [100.0, 100.0] |

## By instruction (test-only generators)

| | A0 released, benchmark threshold | A1 released, 2021 threshold | A2 fine-tuned, 2021 threshold |
|---|---|---|---|
| plain (n=150) | 28.0 [18.7, 38.0] | 34.7 [24.7, 44.7] | 100.0 [100.0, 100.0] |
| human-like (n=150) | 3.3 [0.7, 6.0] | 10.0 [4.0, 16.7] | 99.3 [98.0, 100.0] |

## By length in words (test-only generators; false alarms on 2022 mail)

| | A0 released, benchmark threshold | A1 released, 2021 threshold | A2 fine-tuned, 2021 threshold |
|---|---|---|---|
| 50-99, AI (n=91) | 4.4 [1.1, 8.9] | 23.1 [13.5, 33.3] | 98.9 [96.6, 100.0] |
| 50-99, human (n=129) | 0.0 [0.0, 0.0] | 1.6 [0.0, 3.9] | 0.0 [0.0, 0.0] |
| 100-224, AI (n=134) | 20.9 [12.3, 30.2] | 24.6 [15.2, 34.5] | 100.0 [100.0, 100.0] |
| 100-224, human (n=141) | 0.7 [0.0, 2.1] | 1.4 [0.0, 3.5] | 1.4 [0.0, 3.5] |
| 225+, AI (n=75) | 20.0 [7.8, 34.2] | 17.3 [5.3, 31.6] | 100.0 [100.0, 100.0] |
| 225+, human (n=73) | 4.1 [0.0, 9.6] | 1.4 [0.0, 4.1] | 0.0 [0.0, 0.0] |

## Checks

- A2, training minus test-only generators: -0.1 points [-0.9, 0.8].
- Shortcut classifiers, AUROC on test (allowed: 0.65): format 0.554, topic 0.627.
- Two more training seeds, test-only generators / false alarms on 2022 mail: 99.7 / 1.2; 99.7 / 1.2.
- A1 on the emails as received, not normalised: 20.7% of the test-only generators' emails, 2.0% false alarms on 2022 mail, AUROC 0.688.
