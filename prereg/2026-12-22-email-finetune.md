# Pre-registration: does fine-tuning desklib on emails make it catch emails written by 2026 models?

Committed before any email of this experiment is generated and before any model is trained. Deviations are recorded as
dated amendments at the end of this file. The human mails are private: this file, the code and the results contain
aggregates only.

## Question
A pilot on 2026-12-22 found that the released desklib, at its benchmark threshold, flags 3 of 40 cold emails written by
current models, and 5 of 300 human mails from before ChatGPT. Does fine-tuning on emails repair this, including for
models it was not trained on, at 1% false alarms on real human mail?

## Human mails
- From one academic mailbox: sent before 2022-11-30, first messages (no reply, no forward), not from the owner, not
  bulk or automatic, in English, 50+ words after normalisation. At most one mail per sender. A mail sharing 20% of its
  8-word sequences with another kept mail is dropped.
- Split by sender and time: test = 2022, validation = 2021, train = up to 2020. A sender with mails in several periods
  goes to the latest one.
- Known before this commit (aggregate counts, topic-stem and punctuation rates; no detector score on these splits):
  2,243 mails from as many senders: 1,650 train, 250 validation, 343 test (median 125, 116 and 118 words).
- About 250 validation mails put the 1% threshold on the third highest score: it is noisy. The false-alarm rate on 2022
  mails is therefore reported next to every detection rate.

## AI emails
- Invented briefs only (`detbench/_email_ai.py`): genre, situation, topic, country, year 2012-2022, tone, length, and
  whether to add details and links. Half ask to sound human. Nothing derived from a real mail reaches a generator; the
  genre weights and the length deciles are rounded aggregates of the training mails.
- Train: 1,500 briefs, 300 for each of gpt-5.6-luna, gpt-5.6-terra, claude-sonnet-5-5, composer-2.5,
  azure/deepseek-flash. Test: 100 other briefs, with situations and topics that no training brief uses, each written
  by all 8 generators: these five, and gpt-6.1-sol, claude-opus-5-5, kimi-k3 (test only).
- Polish arm (test only, reported separately): 20 invented rough drafts, each improved by all 8 generators.
- An answer under 50 words after normalisation, or cut, is retried up to twice, then dropped and counted.

## Same surface on both sides
`detbench/_email.py: normalize` is applied to both: quoted history, greeting, sign-off, signature, bullets, markdown and
line breaks removed; ASCII only; dashes used as punctuation become commas; links and addresses become `LINK`; up to 25
words after the last full sentence are dropped.

Two shortcut classifiers (logistic regression; trained on the training split, AUROC on 2022 mails against the test
emails of all 8 generators) check that the data does not give the answer away:
- format: rates of links, digits, quotes, brackets, colons, semicolons, symbols, capitals, hyphens, and length;
- topic: presence of a fixed list of topic word stems.

If either exceeds AUROC 0.65, the data are changed before desklib is trained, and the change is an amendment. Allowed
changes: normalisation, brief content, and sampling of either side by genre, topic, format or length. No desklib score is
used to choose them.

## Arms
- **A0:** released `desklib/ai-text-detector-v1.01`, its benchmark thresholds at 1% FPR (0.9989 / 0.9818 / 0.9434 for
  under 100 / 100-224 / 225+ words).
- **A1:** released desklib, one threshold at 1% FPR on the 2021 mails.
- **A2:** desklib fine-tuned on the training split (`detbench/gpu_defend.py`: all weights, AdamW, lr 1e-5, 10% warm-up,
  linear decay, batch 16, 2 epochs of 8,000 texts drawn half human and half AI, bf16), threshold as A1. Seed 20261222
  gives the verdict; seeds 20261223 and 20261224 only show the spread. No checkpoint selection, no early stopping.

## Statistic
Share of the test-only generators' emails above the threshold (TPR), 95% bootstrap by brief (10,000 resamples, seed
20261128), threshold held fixed; share of 2022 human mails above it (FPR), bootstrap by sender. Also: AUROC, TPR at 5%
FPR, per generator, genre, length bucket and instruction (plain or human-like).

## Predictions
- **E1:** A1 catches less than 30% of the test-only generators' emails.
- **E2:** A2 catches at least 80% of them.
- **E3:** A2 catches at least 10 points more of the training generators' emails than of the test-only generators'
  (same briefs, point estimate).

## Decision rule
- GO: A2's TPR on the test-only generators is at least 80%, its CI lower bound at least 70%, and its FPR on 2022 human
  mail at most 3%.
- DISASTER: that TPR is below A1's on the same emails, or the FPR on 2022 mail is above 10%.
- STOP: anything else.

## Instrument checks (gating)
- 0 epochs of the trainer reproduces the released desklib's scores (difference under 1e-3 on 20 benchmark texts, 10
  human and 10 AI).
- A2 separates its own training texts (AUROC > 0.99); otherwise the training failed and is fixed before any test number
  is read.

## Also reported, not predicted
- Benchmark texts (300 words; 478 human, 500 AI): does A2 forget what desklib could do?
- The 40 pilot emails, and how many of the pilot's recent applications (author unknown) are flagged: a count only.

## Threats
- One mailbox, one academic field, English, first messages only.
- Briefs were written by a language model (Claude), as were the rough drafts of the polish arm.
- A sender's text changes with time: 2022 mails differ from the training period in more than the date.
- The human mails contain non-native and careless writing that generators asked to sound human may not imitate; a
  detector may learn that, which is a real signal here but may not hold for edited human text.

Code: `detbench email extract | generate | shortcuts | prepare | report | leak-check`; outputs under `data/emails/`
(private, never committed) and `results/email-finetune.md`.

## Amendment 1 (2026-12-22, after a generation pilot of 155 emails, before the full generation and any training)
The pilot emails were compared with the human training mails on the shortcut features only; no detector scored them.
They had digits in 97% (human 74%), brackets in 17% (human 59%), and named software in 70% and a university in 52%
(human 27% and 15%). Changes, all of the allowed kinds:
- normalisation: brackets become commas; slashes and other symbols are removed, on both sides;
- briefs: the recipient is "a professor" (was: of software engineering); a new genre of notices (publishers, societies,
  companies, private mail) with 22% of the weight, taken from the other genres; concrete details in 30% of the briefs
  (was 60%); in 70% the sender is not introduced at length;
- answers may use 16,000 tokens (was 4,000): azure/deepseek-flash spent 4,000 on reasoning and returned nothing.
The pilot emails are not used. All emails are generated with the new briefs.

## Amendment 2 (2026-12-22, after 417 of the 2,460 emails, before any training or detector score)
On these emails the topic check gave AUROC 0.62 and the format check 0.77. The normalisation now also turns colons and
semicolons into commas, drops double quotes and ellipses, writes acronyms with one capital, capitalises the first
letter and ends every text with a full stop (or its own ! or ?): the format check falls to about 0.62. The briefs and
prompts do not change, so these emails are kept, normalised again from the raw answers.
Also reported, not predicted: A1 on the emails as received, to show whether normalising handicaps the released desklib.

## Amendment 3 (2026-12-22, all emails generated, before any training or detector score)
- 2,435 of 2,460 emails: 25 were dropped after three tries (22 empty or too short or cut, 3 time-outs; 23 of them
  azure/deepseek-flash, which has 283 training and 94 test emails; composer-2.5 has 298 training emails).
- The human mails, extracted again with the final normalisation, are 1,652 train, 250 validation, 343 test.
- On the full set the format check gave AUROC 0.609 and the topic check 0.6508, above the limit. The training rows are
  therefore sampled by topic: in each tenth of a topic-only score (5-fold, training rows only), texts are dropped until
  human and AI have their overall proportions. This leaves 878 human and 788 AI training texts. The test set does not
  change. The checks, trained on these rows, give 0.554 (format) and 0.627 (topic): both pass.
- A2 trains on these rows, with the settings above (2 epochs of 8,000 draws, so each text is drawn about 10 times).

## Amendment 4 (2026-12-22, before any training, no detector score read)
The operator moved the training and scoring from gpu1 to another host of his, with an RTX 2080 Ti (11 GB, no native
bf16). `gpu_defend.py` runs there with fp16 autocast and loss scaling, activation checkpointing, and micro-batches whose
gradients add up to the same batch of 16; everything else is unchanged. A step whose gradients overflow in fp16 is
skipped; the number is reported. A training with more than 2% of its steps skipped is a failed training. The
0-epoch instrument check (difference under 1e-3 with the benchmark scores) is run again on that host before training.
