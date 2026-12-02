# Sentence-level best-of-N against desklib, rewriter deepseek-v4-flash, RAID texts (prereg/2026-12-01-external-validity.md)

480 RAID 300-word texts against 480 human texts. 7 rewrites per sentence (temperature 1.2), the lowest desklib score kept, up to 2 passes, stop at the human median score.

- Evaded (final desklib <= target, valid): 218/480
- Rewriter calls: 10811, candidates scored: 75590, sentence replacements kept: 9348; calls blocked by Azure's content filter (no candidates, sentence kept): 2
- Validity: 1059 verdicts, 366 fail the task judge, 220 fail the meaning judge; finals walked back to an earlier text: 132, back to the original: 7
- **X1 (desklib TPR@1% CI upper bound <= 10%): supported**; desklib no better than chance (E1's rule): refuted

| detector | AUROC before | AUROC after [95% CI] | TPR@1% before | TPR@1% after [95% CI] |
|---|---|---|---|---|
| desklib | 1.000 | 0.595 [0.558, 0.629] | 100.0 | 4.2 [2.3, 6.0] |
| fastdetectgpt (never queried) | 1.000 | 0.481 [0.444, 0.517] | 99.2 | 6.5 [4.6, 10.6] |
| binoculars (never queried) | 1.000 | 0.466 [0.429, 0.502] | 99.8 | 5.0 [3.3, 8.1] |
| superannotate (never queried) | 0.985 | 0.843 [0.818, 0.866] | 49.4 | 14.8 [8.3, 24.6] |
