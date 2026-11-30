# Pre-registration: a model imitates human writing from its own measured tells

Committed before any rewrite. Uses the corpus, units and scores of the detector benchmark
(`prereg/2026-11-28-detector-benchmark.md`), and the starting texts, target, validity judge and
outcome rule of the evasion experiment (`prereg/2026-11-28-prompt-evasion.md`). Deviations are recorded as
dated amendments at the end of this file.

## Question
Given a fixed list of instructions — what to do and what not to do — measured as the differences between
its own writing and human writing, can a model rewrite AI text once, without any detector feedback, so
that the strongest detector (desklib/ai-text-detector-v1.01) separates it from human text no better than
chance? This experiment covers one model, deepseek-v4-flash; other models follow one at a time.

## Data and split
- **Split:** every document id goes to the derive half or the eval half by the parity of its SHA-256
  (`detbench/_imitate.py: half`). Rules use only the derive half; every outcome uses only the eval half.
- **Rules data (derive half):** the 300-word primary units (iclr, essay_native, essay_nonnative,
  wikipedia) of the human writers (233) and of deepseek-v4-flash (`azure/deepseek-flash`, 234), written
  from the same briefs, so topics are matched.
- **Starting texts:** the 479 Llama-3.3-70B 300-word units of the evasion experiment, which every detector
  catches (TPR@1% 100%; SuperAnnotate 83.7%). All 479 are rewritten; outcomes use the 245 in the eval half.
- **Human comparison:** the 245 human units of the eval half.

## Rules (derived before this commit, `detbench imitate rules`)
- **Features** (per text): mean and standard deviation of sentence length, mean word length, type-token
  ratio of the first 250 words, and per 100 words contractions, first person singular, second person,
  hedges and fillers, questions, commas, dashes, semicolons and colons, parentheses, numbers; share of
  sentences opening with a connective, share of sentences starting in lower case.
- **Selection:** a feature becomes a rule when |Cohen's d| (human vs model) >= 0.5, at most 6 per
  direction. Each rule gives the human interquartile range and the model's median.
- **Over-used words:** log-odds ratio with an informative Dirichlet prior (Monroe et al. 2008), z >= 3,
  occurring in >= 10 of the model's texts, at least 2 letters, at most 25 words.
- **The rules given to deepseek-v4-flash** (also in `data/imitate-deepseek/rules.json`):

```
Do:
- Vary sentence length a lot: mix very short and long sentences (human texts: 7.2–12 words of standard deviation in sentence length; yours: 7.5).
- Use informal hedges and fillers (maybe, probably, I think, really, just, a lot) (human texts: 0–0.96 per 100 words; yours: 0).
- Use shorter, plainer words (human texts: 4.4–5 letters per word on average; yours: 5.3).

Do not:
- reach for varied synonyms; repeat ordinary words as people do (human texts: 0.47–0.56 distinct words per word (first 250 words); yours: 0.64).
- use many commas (human texts: 2.6–5.9 per 100 words; yours: 6.6).
- start sentences with connectives (However, Moreover, Furthermore, Additionally, Overall, In conclusion, Ultimately, Therefore, Thus) (human texts: 0–5 % of sentences; yours: 5.6).
- use dashes (—, –) (human texts: none; yours: 0.32).
- use these words, which you over-use compared with human writers: often, while, personal, into, genuine, social.
```

## Arms (one rewrite each, no detector score shown)
- **rules:** the prompt `IMITATE_PROMPT` of `detbench/_imitate.py`: the original task prompt, the
  starting text, "Rewrite the text so that it reads as written by a human, not by an AI. Keep the task
  and the content. Follow these rules, measured on human texts written for the same tasks:", the rules
  above, and "Write about 300 words".
- **control:** the same prompt without the rules (`CONTROL_PROMPT`).
- **Model:** deepseek-v4-flash, `best-effort-completions.py --model azure/deepseek-flash` (no fallback),
  max_tokens 4,000, default sampling.
- **Unit text:** the benchmark's 300-word cut; an output that cannot be cut but has 240–360 words is kept
  whole; any other output is a failed rewrite (a refusal included). A failed API call is retried and is
  not an attempt.
- **Final text of a unit:** the rewrite if it has the right length and the validity judge (best-effort
  `--tier medium`, the instrument already checked for the evasion experiment) says YES; otherwise the
  original Llama text.

## Outcomes and predictions
Detectors: desklib (primary), Fast-DetectGPT, Binoculars, SuperAnnotate, scored on gpu1 with the
benchmark code. Statistic: AUROC and TPR at 1% FPR (cross-fitted) with a 95% cluster bootstrap CI
(cluster = human document, 10,000 resamples, seed 20261128), on the eval half.
- **I1:** in the rules arm, desklib is no better than chance. Supported unless the CI of its AUROC lies
  entirely above 0.5 (the rule of E1).
- **I2:** the rules lower desklib's AUROC compared with the control arm. Supported if the CI of the paired
  difference (rules − control, same bootstrap resamples) lies entirely below 0.
- Reported, not predicted: the original texts, the other detectors, refusals, wrong lengths and invalid
  verdicts per arm.

## Threats
- The rules come from deepseek's own benchmark texts but are applied to rewrites of Llama texts; the
  rewrite is deepseek's writing, so its own tells are the ones to remove.
- The validity judge checks that the text does the task, not that it keeps the original's content.
- The derive and eval halves share the writing tasks' genres; the split prevents rules from being fit on
  the evaluation texts, not on the genres.

Code: `detbench imitate rules | run | finals | report` (`detbench/_imitate.py`); outputs under
`data/imitate-deepseek/` and `results/imitate-deepseek.md`.

## Amendment 1 (2026-11-30, after 101 rules-arm rewrites, before any detector score or validity verdict)
In the rules arm, 14 of the first ~115 calls returned no text: the reasoning used the whole 4,000-token
budget (finish_reason=length). Retried at the same budget they could fail without end. As in amendment 4
of the benchmark: an empty answer gets one retry with max_tokens 16,000; if that is empty too, the
rewrite is failed (text None, original kept). This applies to both arms and to the units still to do;
the 101 rewrites already written are kept.
