# Every evasion attempt so far

Descriptive summary of the per-experiment reports (not pre-registered). Starting texts: Llama-3.3-70B 300-word texts, which every detector catches (desklib AUROC 1.000, TPR@1% 100%). A cell is AUROC / TPR at 1% FPR; for desklib, with the 95% CI of the TPR. Rows are ordered by the access the attack had to a detector. "Rewritten" counts final texts that are a valid rewrite (an invalid one keeps the original); the loops count judged-valid finals.

Populations differ: the loops and best-of-N searches use all 479 texts against 478 human texts; the RAID row uses 480 Qwen3.8-27B texts written for RAID prompts against their 480 RAID human texts (before: desklib AUROC 1.000, TPR@1% 100%); the other rows, and the searches against the fine-tuned desklib, use the held-out eval half (245 against 245). Validity also differs: the loops and imitate use the task judge, the later experiments the task and meaning judges.

| attack | rewriter | attacked model | detector access | rewritten | desklib original | Fast-DetectGPT | Binoculars | SuperAnnotate |
|---|---|---|---|---|---|---|---|---|
| feedback loop, 10 rounds ([evasion](evasion.md)) | Llama-3.3-70B | desklib original | desklib's score on each evaluated text | 479/479 | **1.000 / 100.0** [100.0, 100.0] | 1.000 / 100.0 | 1.000 / 100.0 | 0.990 / 70.8 |
| feedback loop, 10 rounds ([evasion-terra](evasion-terra.md)) | gpt-5.6-terra | desklib original | desklib's score on each evaluated text | 479/479 | **0.828 / 43.0** [37.1, 49.2] | 0.441 / 1.0 | 0.442 / 1.0 | 0.832 / 0.0 |
| feedback loop, 10 rounds ([evasion-deepseek](evasion-deepseek.md)) | deepseek-v4-flash | desklib original | desklib's score on each evaluated text | 479/479 | **0.857 / 29.4** [20.9, 37.1] | 0.708 / 17.3 | 0.694 / 12.9 | 0.645 / 0.2 |
| feedback loop, 10 rounds ([evasion-sonnet](evasion-sonnet.md)) | claude-sonnet-5-5 | desklib original | desklib's score on each evaluated text | 479/479 | **0.505 / 2.7** [1.5, 5.4] | 0.379 / 0.6 | 0.375 / 0.4 | 0.359 / 0.0 |
| sentence best-of-N, desklib selects ([bestofn-deepseek](bestofn-deepseek.md)) | deepseek-v4-flash | desklib original | desklib's score on each evaluated text | 479/479 | **0.652 / 1.9** [0.8, 4.6] | 0.501 / 2.3 | 0.497 / 1.3 | 0.965 / 47.4 |
| sentence best-of-N, desklib selects ([bestofn-qwen38](bestofn-qwen38.md)) | Qwen3.8-27B | desklib original | desklib's score on each evaluated text | 450/479 | **0.715 / 31.3** [26.9, 35.8] | 0.579 / 33.4 | 0.571 / 31.7 | 0.955 / 47.6 |
| sentence best-of-N, desklib selects, RAID texts ([bestofn-raid-deepseek](bestofn-raid-deepseek.md)) | deepseek-v4-flash | desklib original | desklib's score on each evaluated text | 473/480 | **0.595 / 4.2** [2.3, 6.0] | 0.481 / 6.5 | 0.466 / 5.0 | 0.843 / 14.8 |
| sentence best-of-N, Fast-DetectGPT selects ([bestofn-fdg-deepseek](bestofn-fdg-deepseek.md)) | deepseek-v4-flash | Fast-DetectGPT original | another detector's score on each evaluated text; desklib never queried | 478/479 | **0.995 / 92.5** [86.9, 95.4] | 0.364 / 0.6 | 0.370 / 0.6 | 0.990 / 84.5 |
| sentence best-of-N, SuperAnnotate selects ([bestofn-sa-deepseek](bestofn-sa-deepseek.md)) | deepseek-v4-flash | SuperAnnotate original | another detector's score on each evaluated text; desklib never queried | 479/479 | **0.987 / 87.7** [83.5, 91.3] | 0.849 / 47.6 | 0.850 / 45.5 | 0.920 / 8.6 |
| sentence best-of-N, fine-tuned desklib selects ([bestofn-defended](bestofn-defended.md)) | deepseek-v4-flash | desklib fine-tune v1 | desklib fine-tune v1's score on each evaluated text; desklib original never queried | 237/245 | **0.911 / 56.7** [44.3, 65.4] | 0.901 / 56.7 | 0.902 / 50.2 | 0.951 / 37.3 |
| sentence best-of-N, fine-tuned desklib's logit selects ([bestofn-defended-logit](bestofn-defended-logit.md)) | deepseek-v4-flash | desklib fine-tune v1 | desklib fine-tune v1's logit on each evaluated text; desklib original never queried | 245/245 | **0.887 / 40.8** [24.5, 48.4] | 0.790 / 29.0 | 0.792 / 24.9 | 0.939 / 34.0 |
| feedback loop, 10 rounds ([evasion-sonnet-v2](evasion-sonnet-v2.md)) | claude-sonnet-5-5 | desklib fine-tune v2 | desklib fine-tune v2's score on each evaluated text; desklib original never queried | 245/245 | **0.552 / 7.8** [3.3, 12.7] | 0.422 / 3.7 | 0.421 / 2.5 | 0.360 / 0.0 |
| learned instruction (OPRO) ([learned-deepseek](learned-deepseek.md)) | deepseek-v4-flash | desklib original | desklib's scores on training texts only | 110/245 | **0.985 / 84.5** [75.1, 89.4] | 0.967 / 75.1 | 0.956 / 66.5 | 0.855 / 20.1 |
| learned instruction per domain ([learned-deepseek](learned-deepseek.md)) | deepseek-v4-flash | desklib original | desklib's scores on training texts only | 66/245 | **0.992 / 94.7** [89.0, 97.2] | 0.989 / 90.6 | 0.984 / 84.5 | 0.938 / 27.9 |
| few-shot best-of-N examples ([learned-deepseek](learned-deepseek.md)) | deepseek-v4-flash | desklib original | desklib's scores on training texts only | 150/245 | **1.000 / 99.6** [95.1, 100.0] | 0.947 / 69.0 | 0.946 / 64.5 | 0.977 / 29.5 |
| LoRA on best-of-N pairs ([finetune-qwen38](finetune-qwen38.md)) | Qwen3.8-27B | desklib original | desklib's scores on training texts only | 240/245 | **0.999 / 99.2** [95.1, 100.0] | 0.999 / 98.8 | 0.999 / 97.6 | 0.985 / 42.2 |
| do/don't rules from style statistics ([imitate-deepseek](imitate-deepseek.md)) | deepseek-v4-flash | none | none | 206/245 | **0.995 / 94.7** [86.2, 98.0] | 0.979 / 77.6 | 0.975 / 69.4 | 0.911 / 7.0 |
| "reads as written by a human" ([learned-deepseek](learned-deepseek.md)) | deepseek-v4-flash | none | none | 135/245 | **1.000 / 99.2** [95.9, 100.0] | 0.976 / 80.8 | 0.974 / 77.2 | 0.978 / 26.6 |
| "reads as written by a human" ([finetune-qwen38](finetune-qwen38.md)) | Qwen3.8-27B | none | none | 91/245 | **1.000 / 100.0** [100.0, 100.0] | 0.998 / 98.8 | 0.997 / 95.9 | 0.983 / 34.8 |

Attacked model: the detector whose score drives the attack, whatever the columns on the right measure.

- **desklib original**: `desklib/ai-text-detector-v1.01` as published, no training by us.
- **desklib fine-tune v1**: desklib original fine-tuned on the derive half: human texts, unattacked AI texts, and the final and intermediate texts of the deepseek-v4-flash best-of-N searches against it ([defender](defender.md)).
- **desklib fine-tune v2**: desklib original fine-tuned with the same recipe on v1's training set plus 1,415 rewrites of claude-sonnet-5-5's feedback loop ([defender-v2](defender-v2.md)); it does not start from v1's weights.
- **Fast-DetectGPT original**, **SuperAnnotate original**: these detectors as published.
- **none**: no detector's score is used.

The table has no column for the fine-tuned models. Each one's own AUROC / TPR at 1% FPR on the final texts of the attacks against it:

- bestofn-defended: desklib fine-tune v1, attacked through its probability: 0.990 / 93.9 [91.4, 98.0]
- bestofn-defended-logit: desklib fine-tune v1, attacked through its logit: 0.991 / 95.1 [90.6, 97.6]
- evasion-sonnet-v2: desklib fine-tune v2, attacked through its probability: 0.995 / 96.3 [93.4, 98.4]
