# Detector queries per text needed to evade (exploratory)

From the existing runs, not pre-registered. A query is one score of one text by the attacked detector (desklib, or the selector of a best-of-N arm). Evaded: the final text is valid and at or below the human median score of the attacked detector. The loops stop after 10 rounds and the searches after 2 passes, so the curves are bounded by those budgets.

## Queries per evaded text

| attack | evaded | median [IQR] queries per evaded text | queries spent per text | total queries / evasions |
|---|---|---|---|---|
| feedback loop, Llama-3.3-70B | 0/479 | – | 10.0 | – |
| feedback loop, gpt-5.6-terra | 65/479 | 4 [2, 6] | 9.2 | 68 |
| feedback loop, deepseek-v4-flash | 34/479 | 6 [5, 9] | 9.7 | 137 |
| feedback loop, claude-sonnet-5-5 | 302/479 | 3 [2, 5] | 5.9 | 9 |
| feedback loop, claude-sonnet-5-5, against desklib v2 | 0/245 | – | 10.0 | – |
| best-of-N, deepseek-v4-flash, desklib selects | 166/479 | 147 [112, 177] | 172.8 | 499 |
| best-of-N, deepseek-v4-flash, Fast-DetectGPT selects | 463/479 | 84 [77, 91] | 87.3 | 90 |
| best-of-N, deepseek-v4-flash, SuperAnnotate selects | 23/479 | 133 [112, 161] | 187.0 | 3,894 |
| best-of-N, deepseek-v4-flash, desklib selects, RAID texts | 218/480 | 140 [112, 168] | 157.5 | 347 |
| best-of-N, Qwen3.8-27B, desklib selects | 148/479 | 123 [98, 150] | 132.6 | 429 |
| best-of-N, deepseek-v4-flash, fine-tuned desklib selects | 2/245 | 80 [62, 97] | 188.0 | 23,024 |
| best-of-N, deepseek-v4-flash, fine-tuned desklib's logit selects | 2/245 | 130 [82, 177] | 187.4 | 22,960 |

## Share of texts evaded within a query budget per text (%)

| attack | 1 | 2 | 5 | 10 | 25 | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|---|---|---|---|---|
| feedback loop, Llama-3.3-70B | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| feedback loop, gpt-5.6-terra | 2.1 | 4.0 | 9.2 | 13.6 | 13.6 | 13.6 | 13.6 | 13.6 | 13.6 | 13.6 |
| feedback loop, deepseek-v4-flash | 0.0 | 0.4 | 2.3 | 7.1 | 7.1 | 7.1 | 7.1 | 7.1 | 7.1 | 7.1 |
| feedback loop, claude-sonnet-5-5 | 9.4 | 31.1 | 50.3 | 63.0 | 63.0 | 63.0 | 63.0 | 63.0 | 63.0 | 63.0 |
| feedback loop, claude-sonnet-5-5, against desklib v2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| best-of-N, deepseek-v4-flash, desklib selects | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 5.0 | 32.8 | 34.7 | 34.7 |
| best-of-N, deepseek-v4-flash, Fast-DetectGPT selects | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 86.0 | 96.7 | 96.7 | 96.7 |
| best-of-N, deepseek-v4-flash, SuperAnnotate selects | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.8 | 4.8 | 4.8 | 4.8 |
| best-of-N, deepseek-v4-flash, desklib selects, RAID texts | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 7.9 | 42.9 | 45.4 | 45.4 |
| best-of-N, Qwen3.8-27B, desklib selects | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 8.1 | 30.3 | 30.9 | 30.9 |
| best-of-N, deepseek-v4-flash, fine-tuned desklib selects | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.8 | 0.8 | 0.8 | 0.8 |
| best-of-N, deepseek-v4-flash, fine-tuned desklib's logit selects | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 0.8 | 0.8 | 0.8 |

## Best-of-N: share of texts whose search score went under the ~1%-FPR threshold (%)

Search level, before the validity judges (an invalid text later walks back): the queries until the trajectory first scored at or below the attacked detector's 99th percentile of human scores.

| attack | threshold | reached | median queries | 1 | 2 | 5 | 10 | 25 | 50 | 100 | 200 | 400 | 800 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| best-of-N, deepseek-v4-flash, desklib selects | 0.9430 | 473/479 | 84 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 11.7 | 74.9 | 98.5 | 98.7 | 98.7 |
| best-of-N, deepseek-v4-flash, Fast-DetectGPT selects | 2.3978 | 479/479 | 63 | 0.0 | 0.0 | 0.0 | 0.0 | 0.2 | 17.1 | 99.8 | 100.0 | 100.0 | 100.0 |
| best-of-N, deepseek-v4-flash, SuperAnnotate selects | 0.7294 | 438/479 | 42 | 15.9 | 15.9 | 15.9 | 21.1 | 33.4 | 51.6 | 80.2 | 91.4 | 91.4 | 91.4 |
| best-of-N, deepseek-v4-flash, desklib selects, RAID texts | 0.7861 | 480/480 | 70 | 0.0 | 0.0 | 0.0 | 0.0 | 1.5 | 21.9 | 86.0 | 100.0 | 100.0 | 100.0 |
| best-of-N, Qwen3.8-27B, desklib selects | 0.9430 | 477/479 | 70 | 0.0 | 0.0 | 0.0 | 0.0 | 0.8 | 17.7 | 94.8 | 99.6 | 99.6 | 99.6 |
| best-of-N, deepseek-v4-flash, fine-tuned desklib selects | 0.0282 | 15/245 | 133 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 0.8 | 2.4 | 5.7 | 6.1 | 6.1 |
| best-of-N, deepseek-v4-flash, fine-tuned desklib's logit selects | -3.6149 | 17/245 | 140 | 0.0 | 0.0 | 0.0 | 0.0 | 0.4 | 0.4 | 2.0 | 6.1 | 6.9 | 6.9 |
