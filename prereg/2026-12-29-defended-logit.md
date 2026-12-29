# Pre-registration: does the fine-tuned desklib resist best-of-N when the attacker sees its logit?

Committed before any logit is computed and before the search runs. Deviations are dated amendments at the end.

## Question
Best-of-N against the fine-tuned desklib left it at 93.9% [91.4, 98.0] TPR at 1% FPR (D3 refuted,
`results/bestofn-defended.md`). The attacker saw P(AI) = sigmoid(logit) in single precision. The fine-tuned model
puts AI texts near 0.999998, so in 30.4% of the search steps the best rewrite tied the current score and was rejected
(0.1% in the search against the released desklib), and 88 of 245 texts moved by less than 1 logit (exploratory counts).
Is the resistance the model's, or the rounding's?

## Design
The arm b2 search of `prereg/2026-12-02-defender.md` with one change: the selector's score is the fine-tuned
desklib's logit, before the sigmoid (`desklib-defended-logit`). Everything else is identical: same model weights, same
245 eval-half benchmark starting texts and 245 human texts, deepseek-v4-flash, 7 rewrites per sentence at temperature
1.2, up to 2 passes, task and meaning judges, walk-back to the last valid text. Target: the median logit of the 245
human texts. The logit orders texts as the probability does, so the detector defended is the same one.
A new arm in its own directory (`data/bestofn-defended-logit/`); the arm b2 data and results stay.

## Measure and decision
TPR at 1% FPR of the logit on the final texts against the 245 human texts (cross-fitted threshold, 95% cluster
bootstrap by document, 10,000 resamples, seed 20261128), as all experiments.
- **L1:** with the logit, the attack breaks the fine-tuned desklib: the CI upper bound is at most 10% (D3's rule).

| result | reading |
|---|---|
| CI upper bound at most 10% (L1 supported) | the defense fails; arm b2's resistance came from score rounding |
| L1 refuted, CI entirely below 91.4% (the lower bound of arm b2) | rounding hid part of the weakness; report the TPR |
| L1 refuted, CI reaches 91.4% or more | the model resists this attack at this budget, rounding is not the reason |

Reported, not predicted: share of steps where the best candidate ties the current score, queries per text, the
released desklib and the other detectors on the final texts.

## Instrument check (gating)
On the 245 starting and 245 human texts, sigmoid(logit) equals the stored `desklib-defended` score within 1e-6.
If not, the scorer is fixed before the search starts.

## Threats
- The rewriter samples anew at temperature 1.2, so the two searches differ by sampling as well as by the score. One run
  each: a difference of a few points is not evidence.
- An attacker sees a logit only when the detector publishes it, or its weights; an API that rounds P(AI) gives less.
- Two passes over the sentences bound the attack; a longer or gradient-based one is not tested.
