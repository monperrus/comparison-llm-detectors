# Defending desklib against best-of-N (prereg/2026-12-02-defender.md)

Training or calibration on the derive half of the documents (B1 benchmark and X1 RAID texts); every number below is on the eval half, which the defense never saw.

## Arm a: recalibrate the released desklib (D1: supported)

| dataset | threshold (5% FPR on derive humans) | eval TPR / FPR at it | TPR at 1% / 5% / 10% FPR (cross-fitted) |
|---|---|---|---|
| benchmark | 0.7759 | 6.5 / 5.3 | 2.4 / 7.8 / 16.4 |
| raid | 0.4494 | 4.5 / 3.2 | 2.4 / 5.3 / 10.5 |

## Arm b1: desklib fine-tuned on derive-half texts (D2: supported)

| dataset | texts | n | released AUROC | released TPR@1% [95% CI] | fine-tuned AUROC | fine-tuned TPR@1% [95% CI] |
|---|---|---|---|---|---|---|
| benchmark | best-of-N finals (attacked) | 245 vs 245 | 0.662 | 2.4 [0.4, 5.4] | 0.999 | **99.2** [98.0, 100.0] |
| benchmark | starting texts (unattacked) | 245 vs 245 | 1.000 | 100.0 [100.0, 100.0] | 1.000 | **100.0** [100.0, 100.0] |
| benchmark | X2 finals (Qwen3.8 rewriter, not trained on) | 236 vs 245 | 0.694 | 24.6 [18.1, 29.3] | 1.000 | **99.6** [98.7, 100.0] |
| raid | best-of-N finals (attacked) | 247 vs 252 | 0.610 | 2.4 [0.8, 5.7] | 1.000 | **99.2** [98.4, 100.0] |
| raid | starting texts (unattacked) | 252 vs 252 | 1.000 | 100.0 [100.0, 100.0] | 1.000 | **100.0** [99.6, 100.0] |

Arm b2 (the attack rerun against the fine-tuned desklib, D3): `results/bestofn-defended.md`.
