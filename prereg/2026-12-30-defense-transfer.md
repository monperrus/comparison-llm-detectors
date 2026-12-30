# Pre-registration: does the fine-tuned desklib catch the feedback loops' texts?

Committed before the fine-tuned desklib scores any of the texts below. Deviations are dated amendments at the end.

## Question
desklib fine-tuned on best-of-N texts (`prereg/2026-12-02-defender.md`) catches 99.2% of the texts of that attack, and
a rerun of the attack does not break it. The feedback loop of claude-sonnet-5-5 brings the released desklib to chance
(`results/evasion-sonnet.md`). Its texts differ from the fine-tuning set: whole-text rewrites instead of sentence
replacements, by a model that is not in the set. Does the defense carry over?

## Data
- **AI, attacked:** the final texts of the sonnet, gpt-5.6-terra and deepseek-v4-flash loops whose document is in the
  eval half (`_imitate.half`), so no document of the fine-tuning set. These loops attacked the released desklib and
  never saw the fine-tuned one.
- **AI, not attacked (control):** the benchmark's 300-word texts of the same three generators and domains, eval half.
  Known before: the released desklib catches them only in part (53.8% for sonnet, over both halves).
- **Human:** the 245 eval-half human texts of the other defender experiments.
- **Detectors:** the released and the fine-tuned desklib, the same weights as in `results/defender.md`.

## Measure and decision
TPR at 1% FPR (cross-fitted threshold, 95% cluster bootstrap by document, 10,000 resamples, seed 20261128) and AUROC.
- **G1:** the fine-tuned desklib catches at least 90% of sonnet's attacked texts (the bar of D2).

| result | reading |
|---|---|
| TPR at least 90% (G1 supported) | the defense carries over to an attack and a model it was not trained on |
| G1 refuted, CI upper bound at least 50% | it carries over in part; report the TPR |
| G1 refuted, CI entirely below 50% | the defense is specific to the attack it was trained on |

The control says where a miss comes from: if the fine-tuned desklib also misses sonnet's texts that were never attacked,
the generator explains it, and not the attack. The other two loops and all controls are reported, not predicted. The
kimi-k3 loop is added to the same table when it has run; it does not change G1.

## Instrument check (gating)
The 245 human texts are scored again in the same run: both detectors must give the stored scores within 1e-4.
If not, nothing is reported until the cause is found.

## Threats
- With 245 human texts, a 1% FPR rests on 2 or 3 of them.
- Many loop texts do not keep the content of their starting text (`results/loop-meaning.md`). This concerns the attack's
  usefulness, not whether an AI-written text is caught.
- A loop that attacks the fine-tuned desklib itself is not tested here.
