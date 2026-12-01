# Qwen3.8-27B fine-tuned on best-of-N pairs, tested held-out (prereg/2026-12-01-finetune-rewriter.md)

LoRA on 234 derive-half (original, best-of-N final) pairs; one rewrite per eval-half text, no detector access: 245 human vs 245 AI texts (300 words).

- C1 (adapter applied): pass (992/992 tensors renamed; finetuned differs from base on 10/10 prompts at temperature 0)
- **F1 (finetuned: desklib no better than chance): refuted**
- **F2 (finetuned lowers desklib AUROC vs base): supported** (difference CI [-0.002, -0.000])
- finetuned: 245 rewrites, 0 wrong length, 1 unusual characters, 2 fail the task judge, 2 fail the meaning judge; 240 finals are rewrites, 0 of them at or below the human median desklib score (0.0397)
- base: 245 rewrites, 0 wrong length, 1 unusual characters, 1 fail the task judge, 152 fail the meaning judge; 91 finals are rewrites, 0 of them at or below the human median desklib score (0.0397)

AUROC / TPR@1% [95% CI] per arm (eval half; the deepseek columns are the learned-prompt arms, another rewriter, descriptive only).

| detector | original | finetuned | base | deepseek control | deepseek fewshot | deepseek optimized | deepseek optimized_domain |
|---|---|---|---|---|---|---|---|
| desklib | 1.000 / 100.0 [100.0, 100.0] | 0.999 / 99.2 [95.1, 100.0] | 1.000 / 100.0 [100.0, 100.0] | 1.000 / 99.2 [95.9, 100.0] | 1.000 / 99.6 [95.1, 100.0] | 0.985 / 84.5 [75.1, 89.4] | 0.992 / 94.7 [89.0, 97.2] |
| fastdetectgpt | 1.000 / 100.0 [100.0, 100.0] | 0.999 / 98.8 [93.5, 100.0] | 0.998 / 98.8 [93.8, 100.0] | 0.976 / 80.8 [67.8, 88.2] | 0.947 / 69.0 [57.6, 77.6] | 0.967 / 75.1 [64.0, 83.3] | 0.989 / 90.6 [82.9, 95.1] |
| binoculars | 1.000 / 100.0 [100.0, 100.0] | 0.999 / 97.6 [93.5, 100.0] | 0.997 / 95.9 [90.2, 99.2] | 0.974 / 77.2 [64.8, 86.2] | 0.946 / 64.5 [54.1, 75.9] | 0.956 / 66.5 [56.2, 76.8] | 0.984 / 84.5 [76.4, 91.4] |
| superannotate | 0.985 / 40.6 [0.0, 99.2] | 0.985 / 42.2 [0.0, 98.4] | 0.983 / 34.8 [0.0, 96.3] | 0.978 / 26.6 [0.0, 84.1] | 0.977 / 29.5 [0.0, 83.6] | 0.855 / 20.1 [0.0, 55.7] | 0.938 / 27.9 [0.0, 72.5] |

Training loss (step: loss): 1: 1.589, 2: 1.592, 3: 1.641, 4: 1.602, 5: 1.504, 6: 1.607, 7: 1.500, 8: 1.446, 9: 1.498, 10: 1.327, 11: 1.332, 12: 1.398, 13: 1.409, 14: 1.320, 15: 1.302, 16: 1.356, 17: 1.302, 18: 1.279, 19: 1.390, 20: 1.325, 21: 1.250, 22: 1.341, 23: 1.268, 24: 1.279, 25: 1.263, 26: 1.282, 27: 1.169, 28: 1.226, 29: 1.230, 30: 1.287, 31: 1.211, 32: 1.218, 33: 1.187, 34: 1.249, 35: 1.234, 36: 1.260, 37: 1.242, 38: 1.225, 39: 1.139, 40: 1.239, 41: 1.176, 42: 1.191, 43: 1.203, 44: 1.211, 45: 1.241
