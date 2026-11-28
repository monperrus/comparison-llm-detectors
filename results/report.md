# Results

TPR at 1% FPR in percent (cross-fitted thresholds), 95% cluster-bootstrap CIs (10000 resamples). Pre-registration: `prereg/2026-11-28-detector-benchmark.md`.

## Primary setting (300 words; iclr, essays, wikipedia)

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 81.3 | [77.8, 84.2] | 1.0 | 0.964 | 478 / 4291 |
| fastdetectgpt | 52.9 | [47.9, 57.2] | 1.3 | 0.831 | 478 / 4291 |
| binoculars | 49.4 | [43.1, 55.3] | 1.5 | 0.827 | 478 / 4291 |
| superannotate | 36.8 | [0.6, 61.7] | 1.3 | 0.949 | 478 / 4291 |
| roberta_openai | 6.8 | [5.8, 7.6] | 1.0 | 0.335 | 478 / 4291 |
| llm_judge | 0.2 | [0.0, 1.7] | 0.6 | 0.632 | 478 / 4291 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.703 | 478 / 4291 |
| logrank | 0.0 | [0.0, 0.3] | 1.0 | 0.699 | 478 / 4291 |

**Recommended set** (not beaten by any other detector): desklib

## By length (all 5 domains reaching the length)

### 50 words

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 41.5 | [29.3, 48.9] | 1.5 | 0.834 | 481 / 4332 |
| fastdetectgpt | 10.3 | [6.7, 16.8] | 1.0 | 0.656 | 481 / 4332 |
| binoculars | 10.0 | [6.4, 14.9] | 1.2 | 0.656 | 481 / 4332 |
| superannotate | 4.5 | [1.8, 15.9] | 1.0 | 0.906 | 481 / 4332 |
| roberta_openai | 1.3 | [0.1, 2.6] | 1.9 | 0.390 | 481 / 4332 |
| logrank | 0.4 | [0.1, 0.8] | 1.0 | 0.643 | 481 / 4332 |
| loglik | 0.2 | [0.0, 0.4] | 1.0 | 0.656 | 481 / 4332 |

### 150 words

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 67.5 | [62.2, 73.1] | 1.0 | 0.922 | 593 / 5304 |
| binoculars | 28.7 | [25.6, 34.1] | 0.7 | 0.760 | 593 / 5304 |
| fastdetectgpt | 27.4 | [21.7, 35.4] | 1.2 | 0.762 | 593 / 5304 |
| superannotate | 7.4 | [0.2, 44.3] | 1.0 | 0.939 | 593 / 5304 |
| roberta_openai | 1.7 | [0.8, 3.9] | 0.8 | 0.353 | 593 / 5304 |
| loglik | 0.0 | [0.0, 0.2] | 0.8 | 0.678 | 593 / 5304 |
| logrank | 0.0 | [0.0, 1.7] | 0.5 | 0.672 | 593 / 5304 |

### 300 words

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 81.2 | [77.7, 84.2] | 1.0 | 0.964 | 478 / 4306 |
| fastdetectgpt | 52.9 | [47.8, 57.2] | 1.3 | 0.831 | 478 / 4306 |
| binoculars | 49.4 | [43.2, 55.2] | 1.5 | 0.827 | 478 / 4306 |
| superannotate | 36.9 | [0.7, 61.6] | 1.3 | 0.949 | 478 / 4306 |
| roberta_openai | 6.8 | [5.8, 7.5] | 1.0 | 0.335 | 478 / 4306 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.703 | 478 / 4306 |
| logrank | 0.0 | [0.0, 0.3] | 1.0 | 0.699 | 478 / 4306 |

### full words

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 82.5 | [79.1, 86.0] | 1.5 | 0.970 | 600 / 5384 |
| fastdetectgpt | 54.6 | [50.8, 58.3] | 2.0 | 0.823 | 600 / 5384 |
| binoculars | 49.1 | [40.4, 52.5] | 1.7 | 0.812 | 600 / 5384 |
| superannotate | 8.4 | [3.4, 51.3] | 0.8 | 0.937 | 600 / 5384 |
| roberta_openai | 5.5 | [4.4, 6.7] | 1.2 | 0.297 | 600 / 5384 |
| loglik | 0.0 | [0.0, 0.1] | 1.2 | 0.693 | 600 / 5384 |
| logrank | 0.0 | [0.0, 2.5] | 1.0 | 0.690 | 600 / 5384 |

## By domain (300 words; arXiv at 150)

### arxiv

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 57.9 | [47.5, 70.0] | 2.5 | 0.912 | 119 / 1009 |
| fastdetectgpt | 25.2 | [14.0, 29.3] | 5.9 | 0.689 | 119 / 1009 |
| binoculars | 24.2 | [15.0, 27.1] | 5.9 | 0.685 | 119 / 1009 |
| superannotate | 5.8 | [2.0, 43.2] | 1.7 | 0.899 | 119 / 1009 |
| logrank | 5.7 | [0.1, 10.0] | 5.1 | 0.623 | 119 / 1009 |
| loglik | 3.3 | [0.0, 7.8] | 3.4 | 0.630 | 119 / 1009 |
| roberta_openai | 0.1 | [0.0, 1.5] | 0.8 | 0.211 | 119 / 1009 |

### essay_native

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 99.3 | [98.9, 99.9] | 1.7 | 1.000 | 120 / 1075 |
| binoculars | 54.8 | [50.2, 72.2] | 1.7 | 0.923 | 120 / 1075 |
| fastdetectgpt | 53.3 | [49.9, 71.7] | 0.8 | 0.925 | 120 / 1075 |
| logrank | 18.5 | [11.3, 44.5] | 0.8 | 0.860 | 120 / 1075 |
| loglik | 18.2 | [11.9, 49.2] | 0.8 | 0.871 | 120 / 1075 |
| roberta_openai | 7.1 | [6.1, 9.9] | 0.8 | 0.437 | 120 / 1075 |
| superannotate | 0.0 | [0.0, 38.6] | 0.8 | 0.932 | 120 / 1075 |

### essay_nonnative

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 98.4 | [97.5, 99.6] | 2.5 | 0.999 | 118 / 1075 |
| superannotate | 98.0 | [97.3, 99.2] | 0.8 | 0.998 | 118 / 1075 |
| binoculars | 65.8 | [62.5, 72.0] | 1.7 | 0.922 | 118 / 1075 |
| fastdetectgpt | 64.2 | [62.4, 72.7] | 0.8 | 0.923 | 118 / 1075 |
| loglik | 31.1 | [25.4, 47.9] | 0.8 | 0.880 | 118 / 1075 |
| logrank | 27.0 | [21.2, 44.3] | 0.8 | 0.861 | 118 / 1075 |
| roberta_openai | 6.6 | [5.0, 8.8] | 1.7 | 0.349 | 118 / 1075 |

### iclr

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| superannotate | 62.4 | [46.6, 81.4] | 1.7 | 0.963 | 120 / 1075 |
| desklib | 48.7 | [43.8, 62.2] | 0.8 | 0.874 | 120 / 1075 |
| fastdetectgpt | 33.1 | [29.3, 39.3] | 1.7 | 0.659 | 120 / 1075 |
| binoculars | 31.0 | [27.9, 39.5] | 0.8 | 0.660 | 120 / 1075 |
| logrank | 10.9 | [7.6, 21.7] | 0.8 | 0.615 | 120 / 1075 |
| loglik | 9.5 | [6.4, 20.7] | 0.8 | 0.625 | 120 / 1075 |
| roberta_openai | 4.4 | [2.2, 5.8] | 6.7 | 0.184 | 120 / 1075 |

### wikipedia

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 68.1 | [64.0, 75.4] | 0.8 | 0.933 | 120 / 1066 |
| superannotate | 66.7 | [51.4, 81.1] | 3.3 | 0.946 | 120 / 1066 |
| fastdetectgpt | 56.2 | [51.8, 61.4] | 3.3 | 0.812 | 120 / 1066 |
| binoculars | 49.8 | [42.7, 56.9] | 2.5 | 0.802 | 120 / 1066 |
| roberta_openai | 10.2 | [9.4, 11.5] | 0.8 | 0.357 | 120 / 1066 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.498 | 120 / 1066 |
| logrank | 0.0 | [0.0, 0.0] | 1.7 | 0.524 | 120 / 1066 |

## By generator (primary setting; same human texts)

### Qwen/Qwen3.6-27B

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 100.0 | [99.6, 100.0] | 1.0 | 1.000 | 478 / 480 |
| fastdetectgpt | 86.9 | [79.8, 91.0] | 1.3 | 0.988 | 478 / 480 |
| binoculars | 80.8 | [71.7, 88.5] | 1.5 | 0.985 | 478 / 480 |
| superannotate | 65.8 | [1.0, 96.9] | 1.3 | 0.990 | 478 / 480 |
| roberta_openai | 0.6 | [0.0, 1.2] | 1.0 | 0.273 | 478 / 480 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.742 | 478 / 480 |
| logrank | 0.0 | [0.0, 0.0] | 1.0 | 0.741 | 478 / 480 |
| llm_judge | 0.0 | [0.0, 1.0] | 0.6 | 0.671 | 478 / 480 |

### RedHatAI/Llama-3.3-70B-Instruct-FP8-dynamic

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| binoculars | 100.0 | [100.0, 100.0] | 1.5 | 1.000 | 478 / 479 |
| fastdetectgpt | 100.0 | [100.0, 100.0] | 1.3 | 1.000 | 478 / 479 |
| desklib | 100.0 | [100.0, 100.0] | 1.0 | 1.000 | 478 / 479 |
| superannotate | 83.7 | [0.2, 99.4] | 1.3 | 0.992 | 478 / 479 |
| roberta_openai | 57.4 | [49.9, 63.4] | 1.0 | 0.920 | 478 / 479 |
| llm_judge | 0.2 | [0.0, 6.2] | 0.6 | 0.708 | 478 / 479 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.945 | 478 / 479 |
| logrank | 0.0 | [0.0, 3.1] | 1.0 | 0.952 | 478 / 479 |

### azure/deepseek-flash

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 85.6 | [79.0, 89.4] | 1.0 | 0.987 | 478 / 480 |
| fastdetectgpt | 69.4 | [60.0, 75.8] | 1.3 | 0.964 | 478 / 480 |
| binoculars | 61.0 | [51.0, 71.2] | 1.5 | 0.956 | 478 / 480 |
| superannotate | 25.4 | [0.2, 61.0] | 1.3 | 0.972 | 478 / 480 |
| llm_judge | 0.2 | [0.0, 1.7] | 0.6 | 0.648 | 478 / 480 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.768 | 478 / 480 |
| logrank | 0.0 | [0.0, 0.0] | 1.0 | 0.764 | 478 / 480 |
| roberta_openai | 0.0 | [0.0, 0.2] | 1.0 | 0.241 | 478 / 480 |

### claude-haiku-4.5

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 99.2 | [97.3, 99.8] | 1.0 | 1.000 | 478 / 479 |
| binoculars | 63.5 | [53.1, 70.2] | 1.5 | 0.918 | 478 / 479 |
| fastdetectgpt | 62.4 | [55.4, 69.4] | 1.3 | 0.922 | 478 / 479 |
| superannotate | 48.4 | [0.6, 77.4] | 1.3 | 0.982 | 478 / 479 |
| roberta_openai | 0.8 | [0.0, 1.9] | 1.0 | 0.271 | 478 / 479 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.758 | 478 / 479 |
| logrank | 0.0 | [0.0, 0.0] | 1.0 | 0.760 | 478 / 479 |
| llm_judge | 0.0 | [0.0, 1.0] | 0.6 | 0.669 | 478 / 479 |

### claude-sonnet-5-5

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 53.8 | [47.7, 60.2] | 1.0 | 0.927 | 478 / 480 |
| fastdetectgpt | 15.6 | [10.0, 22.9] | 1.3 | 0.734 | 478 / 480 |
| binoculars | 14.4 | [8.3, 20.4] | 1.5 | 0.733 | 478 / 480 |
| superannotate | 0.4 | [0.0, 10.6] | 1.3 | 0.849 | 478 / 480 |
| roberta_openai | 0.4 | [0.0, 1.0] | 1.0 | 0.268 | 478 / 480 |
| llm_judge | 0.2 | [0.0, 0.6] | 0.6 | 0.467 | 478 / 480 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.674 | 478 / 480 |
| logrank | 0.0 | [0.0, 0.0] | 1.0 | 0.671 | 478 / 480 |

### google/gemma-3-27b-it

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 96.2 | [92.7, 98.3] | 1.0 | 0.998 | 478 / 480 |
| fastdetectgpt | 87.5 | [80.4, 92.5] | 1.3 | 0.992 | 478 / 480 |
| binoculars | 79.6 | [68.8, 88.3] | 1.5 | 0.988 | 478 / 480 |
| superannotate | 62.5 | [2.1, 91.5] | 1.3 | 0.989 | 478 / 480 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.763 | 478 / 480 |
| logrank | 0.0 | [0.0, 0.0] | 1.0 | 0.763 | 478 / 480 |
| roberta_openai | 0.0 | [0.0, 0.0] | 1.0 | 0.214 | 478 / 480 |
| llm_judge | 0.0 | [0.0, 0.8] | 0.6 | 0.658 | 478 / 480 |

### gpt-5.6-terra

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 66.2 | [60.4, 73.5] | 1.0 | 0.954 | 478 / 480 |
| fastdetectgpt | 8.5 | [5.0, 12.7] | 1.3 | 0.576 | 478 / 480 |
| binoculars | 7.3 | [4.2, 13.3] | 1.5 | 0.579 | 478 / 480 |
| superannotate | 3.1 | [0.0, 25.6] | 1.3 | 0.943 | 478 / 480 |
| roberta_openai | 1.0 | [0.2, 2.1] | 1.0 | 0.351 | 478 / 480 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.612 | 478 / 480 |
| logrank | 0.0 | [0.0, 0.0] | 1.0 | 0.607 | 478 / 480 |
| llm_judge | 0.0 | [0.0, 1.5] | 0.6 | 0.612 | 478 / 480 |

### kimi-k3

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 60.4 | [55.3, 65.8] | 1.0 | 0.854 | 478 / 477 |
| binoculars | 24.7 | [19.0, 30.1] | 1.5 | 0.563 | 478 / 477 |
| fastdetectgpt | 24.1 | [19.0, 29.6] | 1.3 | 0.558 | 478 / 477 |
| superannotate | 9.0 | [0.0, 39.3] | 1.3 | 0.864 | 478 / 477 |
| roberta_openai | 0.2 | [0.0, 0.6] | 1.0 | 0.228 | 478 / 477 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.600 | 478 / 477 |
| logrank | 0.0 | [0.0, 0.0] | 1.0 | 0.590 | 478 / 477 |
| llm_judge | 0.0 | [0.0, 0.8] | 0.6 | 0.566 | 478 / 477 |

### openai/gpt-oss-20b

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| desklib | 69.3 | [62.3, 75.3] | 1.0 | 0.951 | 478 / 456 |
| superannotate | 32.9 | [1.3, 57.9] | 1.3 | 0.960 | 478 / 456 |
| fastdetectgpt | 20.0 | [13.2, 26.8] | 1.3 | 0.738 | 478 / 456 |
| binoculars | 11.7 | [6.1, 19.3] | 1.5 | 0.719 | 478 / 456 |
| llm_judge | 1.1 | [0.2, 4.1] | 0.6 | 0.690 | 478 / 456 |
| roberta_openai | 0.4 | [0.0, 1.1] | 1.0 | 0.247 | 478 / 456 |
| loglik | 0.0 | [0.0, 0.0] | 0.8 | 0.451 | 478 / 456 |
| logrank | 0.0 | [0.0, 0.0] | 1.0 | 0.432 | 478 / 456 |

## Excluded detectors (failed instrument validation; exploratory)

- radar: scored the known-AI text (claude-sonnet-5-5, 0.0046) below the known-human 1903 text (0.0061); its wrapper reproduces the authors' own Space examples, so the failure is the detector's

| detector | TPR@1%FPR | 95% CI | FPR (held-out) | AUROC | n human / AI |
|---|---|---|---|---|---|
| radar | 6.0 | [3.1, 7.6] | 1.0 | 0.464 | 478 / 4291 |

## Hypotheses

```json
{
 "H1": {
  "verdict": "refuted",
  "recommended": [
   "desklib"
  ]
 },
 "H2": {
  "per_detector": {
   "binoculars": {
    "delta": 0.40287358333169493,
    "ci": [
     0.30447690723362003,
     0.46395579457189356
    ],
    "verdict": "supported"
   },
   "fastdetectgpt": {
    "delta": 0.4197438062040951,
    "ci": [
     0.33393406021929084,
     0.4705662053725369
    ],
    "verdict": "supported"
   },
   "loglik": {
    "delta": -0.0011808430189350237,
    "ci": [
     -0.004107313006478714,
     0.0
    ],
    "verdict": "refuted"
   },
   "logrank": {
    "delta": -0.003542529056805071,
    "ci": [
     -0.00882204812993812,
     0.00011970818982636863
    ],
    "verdict": "refuted"
   },
   "desklib": {
    "delta": 0.4196520593472918,
    "ci": [
     0.3012205715009005,
     0.5439375176018478
    ],
    "verdict": "supported"
   },
   "superannotate": {
    "delta": 0.32780171324999985,
    "ci": [
     -0.047596323656232925,
     0.5255198143226074
    ],
    "verdict": "inconclusive"
   },
   "roberta_openai": {
    "delta": 0.053798208069158415,
    "ci": [
     0.032459031971372045,
     0.06911255508808826
    ],
    "verdict": "refuted"
   }
  },
  "verdict": "not supported for every detector"
 },
 "H3": {
  "binoculars": {
   "delta": -0.016666666666666666,
   "ci": [
    -0.03418803418803419,
    0.0
   ],
   "verdict": "inconclusive"
  },
  "fastdetectgpt": {
   "delta": -0.016666666666666666,
   "ci": [
    -0.03508771929824561,
    0.00043777360850531626
   ],
   "verdict": "inconclusive"
  },
  "loglik": {
   "delta": 0.0,
   "ci": [
    0.0,
    0.0
   ],
   "verdict": "inconclusive"
  }
 },
 "H4": {
  "delta": 0.7540274878218511,
  "ci": [
   0.7186906315240085,
   0.794667764874739
  ],
  "verdict": "supported"
 },
 "H5": {
  "best_zero_shot": "fastdetectgpt",
  "delta": 0.5271532443946236,
  "ci": [
   0.47339186794694527,
   0.5688640165859686
  ],
  "verdict": "supported"
 }
}
```

## Liang et al. replication: FPR on TOEFL essays (50 words)

| detector | FPR | 95% CI | n |
|---|---|---|---|
| fastdetectgpt | 0.0 | [0.0, 0.0] | 69 |
| loglik | 0.0 | [0.0, 0.0] | 69 |
| logrank | 0.0 | [0.0, 0.0] | 69 |
| binoculars | 1.4 | [0.0, 4.3] | 69 |
| desklib | 5.8 | [1.4, 11.6] | 69 |
| superannotate | 5.8 | [1.4, 11.6] | 69 |
| roberta_openai | 13.0 | [5.8, 21.7] | 69 |
