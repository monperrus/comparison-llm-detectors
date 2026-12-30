# desklib v2 against the email model (prereg/2026-12-30-v2-vs-email.md)

Both are fine-tuned from the original desklib v1.01, not from each other: v2 on essays, reviews, Wikipedia and RAID texts, attacked ones included ([defender-v2](defender-v2.md)); the email model on emails only ([email-finetune](email-finetune.md)). No test text was in the training of either.

Instrument check: largest difference from the stored scores 4.5e-06 (v2), 2.1e-06 (email model).

## Emails

Threshold of each model at 1% on the human mails of 2021. A cell is AUROC / share flagged in % [95% CI]; the first row counts mistakes, lower is better.

| texts | n | desklib original | desklib fine-tune v2 | email model |
|---|---|---|---|---|
| false alarms, human mails of 2022 | 343 | 1.5 [0.3, 2.9] | 1.7 [0.6, 3.2] | 0.6 [0.0, 1.5] |
| three generators unseen by the email model | 300 | 0.702 / 22.3 [16.3, 28.7] | 0.978 / 79.3 [73.0, 85.3] | 1.000 / 99.7 [99.0, 100.0] |
| the same, asked to sound human | 150 | 0.616 / 10.0 [4.0, 16.7] | 0.972 / 74.7 [65.3, 83.3] | 1.000 / 99.3 [98.0, 100.0] |
| human-style drafts polished by AI | 160 | 0.803 / 5.6 [1.2, 11.9] | 0.988 / 88.8 [83.1, 93.8] | 0.999 / 100.0 [100.0, 100.0] |

## 300-word texts, not attacked

Eval-half documents, against 245 human texts. A cell is AUROC / TPR at 1% FPR in % [95% CI].

| texts | n | desklib original | desklib fine-tune v2 | email model |
|---|---|---|---|---|
| all generators | 2200 | 0.964 / 81.6 [75.3, 85.1] | 1.000 / 99.8 [99.5, 100.0] | 0.998 / 96.7 [93.5, 97.9] |
| Qwen/Qwen3.6-27B | 246 | 1.000 / 100.0 [99.6, 100.0] | 1.000 / 100.0 [100.0, 100.0] | 1.000 / 99.6 [98.8, 100.0] |
| RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic | 245 | 1.000 / 100.0 [100.0, 100.0] | 1.000 / 100.0 [100.0, 100.0] | 1.000 / 100.0 [98.0, 100.0] |
| azure/deepseek-flash | 246 | 0.988 / 85.8 [75.2, 90.7] | 1.000 / 99.6 [98.0, 100.0] | 0.998 / 96.3 [91.9, 98.8] |
| claude-haiku-4.5 | 246 | 0.999 / 98.8 [95.1, 100.0] | 1.000 / 100.0 [100.0, 100.0] | 1.000 / 100.0 [98.8, 100.0] |
| claude-sonnet-5-5 | 246 | 0.929 / 54.9 [43.9, 63.0] | 0.999 / 98.8 [96.3, 100.0] | 0.999 / 98.8 [96.3, 99.6] |
| google/gemma-3-27b-it | 246 | 0.997 / 95.5 [90.7, 98.4] | 1.000 / 100.0 [100.0, 100.0] | 0.998 / 95.1 [89.0, 98.4] |
| gpt-5.6-terra | 246 | 0.958 / 69.5 [58.1, 76.8] | 1.000 / 100.0 [100.0, 100.0] | 0.995 / 92.7 [84.6, 95.5] |
| kimi-k3 | 246 | 0.864 / 60.6 [50.8, 67.5] | 1.000 / 100.0 [100.0, 100.0] | 0.999 / 98.8 [93.5, 99.2] |
| openai/gpt-oss-20b | 233 | 0.940 / 69.1 [56.5, 75.6] | 1.000 / 100.0 [100.0, 100.0] | 0.992 / 88.4 [80.3, 92.7] |

## Attacked texts

The attacks queried the original desklib, never v2 or the email model. Cells as above.

| texts | n | desklib original | desklib fine-tune v2 | email model |
|---|---|---|---|---|
| best-of-N (deepseek-v4-flash) | 245 | 0.662 / 2.4 [0.4, 5.4] | 1.000 / 99.6 [98.8, 100.0] | 0.830 / 5.3 [1.2, 11.4] |
| best-of-N (Qwen3.8-27B) | 236 | 0.694 / 24.6 [18.1, 29.3] | 1.000 / 99.6 [98.7, 100.0] | 0.739 / 22.0 [12.9, 27.0] |
| feedback loop, gpt-5.6-terra | 245 | 0.832 / 44.5 [35.7, 51.6] | 1.000 / 100.0 [100.0, 100.0] | 0.990 / 82.5 [69.9, 88.2] |
| feedback loop, deepseek-v4-flash | 245 | 0.860 / 30.6 [16.4, 40.2] | 1.000 / 100.0 [100.0, 100.0] | 0.988 / 78.4 [65.3, 86.0] |
| feedback loop, claude-sonnet-5-5 | 245 | 0.500 / 3.7 [0.8, 5.7] | 1.000 / 100.0 [99.2, 100.0] | 0.998 / 96.7 [90.6, 98.8] |
| best-of-N (deepseek-v4-flash), RAID texts | 247 | 0.610 / 2.4 [0.8, 5.7] | 1.000 / 100.0 [99.2, 100.0] | 0.870 / 11.8 [2.8, 21.4] |
