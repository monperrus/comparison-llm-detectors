# deepseek-v4-flash imitates human writing (prereg/2026-11-30-imitate-human.md)

One rewrite of each starting Llama-3.3-70B text, no detector feedback. Evaluation half: 245 human vs 245 AI texts (300 words).

- **I1 (rules arm: desklib no better than chance): refuted**
- **I2 (rules arm lowers desklib AUROC vs control): supported** (difference CI [-0.012, -0.001])
- rules: 479 rewrites, 75 wrong length (0 refusals), 10 judged invalid; 394 finals are rewrites
- control: 479 rewrites, 18 wrong length (0 refusals), 0 judged invalid; 461 finals are rewrites

| detector | AUROC original / control / rules [95% CI] | TPR@1% original / control / rules [95% CI] |
|---|---|---|
| desklib | 1.000 / 0.999 / 0.995 [0.987, 0.999] | 100.0 / 98.8 / 94.7 [86.2, 98.0] |
| fastdetectgpt | 1.000 / 0.949 / 0.979 [0.967, 0.988] | 100.0 / 62.8 / 77.6 [56.9, 86.6] |
| binoculars | 1.000 / 0.942 / 0.975 [0.963, 0.985] | 100.0 / 53.5 / 69.4 [52.4, 84.6] |
| superannotate | 0.985 / 0.969 / 0.911 [0.883, 0.937] | 40.6 / 17.6 / 7.0 [0.0, 26.8] |

## Did the model follow the rules? (exploratory)

Median per text (word rows: mean count per text), right-length rewrites only.

| rule | human IQR | original | control | rules |
|---|---|---|---|---|
| sent_len_sd | 7.23–11.76 | 5.57 | 6.86 | 4.25 |
| hedges | 0.00–0.96 | 0.00 | 1.96 | 4.06 |
| ttr | 0.47–0.56 | 0.53 | 0.64 | 0.60 |
| word_len | 4.37–5.01 | 5.30 | 4.71 | 4.45 |
| commas | 2.64–5.94 | 6.41 | 6.25 | 3.39 |
| openers | 0.00–5.00 | 14.29 | 0.00 | 0.00 |
| dashes | 0.00–0.00 | 0.00 | 0.72 | 0.00 |
| word 'often' per text |  | 0.47 | 0.13 | 0.02 |
| word 'while' per text |  | 0.55 | 0.30 | 0.10 |
| word 'personal' per text |  | 0.18 | 0.05 | 0.01 |
| word 'into' per text |  | 0.33 | 0.57 | 0.35 |
| word 'genuine' per text |  | 0.03 | 0.02 | 0.00 |
| word 'social' per text |  | 0.28 | 0.11 | 0.02 |

## Rules given to the model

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
