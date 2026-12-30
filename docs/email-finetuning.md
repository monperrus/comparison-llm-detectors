# How we fine-tuned desklib on emails

Results: [`results/email-finetune.md`](../results/email-finetune.md). Rules fixed before the data existed:
[`prereg/2026-12-22-email-finetune.md`](../prereg/2026-12-22-email-finetune.md), with four amendments.
The mails and the trained models are private; this document holds aggregates only.

## Why

[desklib](https://huggingface.co/desklib/ai-text-detector-v1.01) was the best free detector in our benchmark (81.3% of AI
texts caught at 1% false alarms), but it missed emails. In a pilot it caught 3 of 40 cold emails written by current models. We asked
whether fine-tuning repairs this, also for models it never saw, without accusing human writers.

## The process

```
real mail before ChatGPT ──► filter, one per sender ──► split by year ─┐
                                                                       ├─► normalise ─► shortcut checks ─► balance topics ─► train ─► test
invented briefs ──► 8 language models ──► split by brief and model ────┘
```

### 1. Human emails
- Source: one academic mailbox, mail sent before 2022-11-30, the release of ChatGPT. The date is what makes the label "human" safe.
- Kept: first messages from people, in English, with 50 words or more. Dropped: replies, forwards, bulk and automatic mail,
  the owner's own mail.
- At most one mail per sender, and no two mails that share 20% of their 8-word sequences. Otherwise a frequent sender or a
  template could be on both sides of the split and inflate the result.
- Split by time: up to 2020 to train (1,652), 2021 to set the threshold (250), 2022 to test (343).

### 2. AI emails
- Written from **invented** briefs (genre, situation, topic, country, year, tone, length). No private mail, and nothing
  derived from one, was sent to a model provider. Only the mix of genres and lengths follows the real mail.
- Half of the briefs ask the model to sound human.
- Five models write the training emails, about 300 each: gpt-5.6-luna, gpt-5.6-terra, claude-sonnet-5-5, composer-2.5,
  deepseek-flash. Three more appear only in the test: gpt-6.1-sol, claude-opus-5-5, kimi-k3.
- The test uses 100 other briefs, with situations and topics absent from training.
- 20 invented rough drafts, each improved by all 8 models, test AI polishing of human-style text.

### 3. Remove the shortcuts
A detector can score well for a bad reason: AI emails have tidier dashes, or talk more about software. So:
- Both sides go through the same normalisation (`detbench/_email.py: normalize`). It removes the quoted history, greeting,
  sign-off, signature, bullets and line breaks, turns links into `LINK`, and flattens dashes, quotes, brackets and accents.
- Two simple classifiers then try to separate the sides from format alone and from topic alone. The limit was AUROC 0.65
  (0.5 is chance). First attempts failed: format reached 0.77. After better briefs, stronger normalisation and balancing the
  training texts by topic, they reach 0.554 and 0.627.
- Balancing leaves **878 human and 788 AI emails** to train on.

### 4. Train
| Setting | Value |
|---|---|
| Starting point | the released desklib (DeBERTa-v3-large, mean pooling, one output) |
| Trained | all weights |
| Data per epoch | 8,000 draws with replacement, half human, half AI |
| Epochs | 2 (1,000 steps, batch of 16) |
| Optimiser | AdamW, learning rate 1e-5, 10% warm-up, then linear decay |
| Input | first 768 tokens |
| Hardware | one RTX 2080 Ti (11 GB): fp16, activation checkpointing, micro-batches |
| Time | about 40 minutes per model, scoring included |

No checkpoint was selected and nothing was tuned on the test set. Three seeds were trained: the first gives the verdict,
the other two show the spread. Before training, a run of 0 epochs had to reproduce the released model's scores, which
proves that saving, loading and scoring are correct.

### 5. Set the threshold
The model gives a score between 0 and 1. An email is flagged above the score that only 1% of the 2021 human mails exceed.
This threshold is specific to each trained model: 0.9987, 0.1154 and 0.9151 for the three seeds. Never reuse one
with another model. It rests on 2 or 3 mails out of 250, so it is noisy; always read the false-alarm rate on 2022 mail beside it.

### 6. Test
| | Released desklib | Fine-tuned |
|---|---|---|
| Caught, three models absent from training | 22.3% | **99.7%** [99.0, 100.0] |
| Caught, emails asked to sound human | 10.0% | 99.3% |
| Caught, polished drafts | 5.6% | 100% |
| False alarms, 2022 human mail | 1.5% | **0.6%** [0.0, 1.5] |
| Caught, 300-word benchmark texts | 80.8% | 93.0% |

The rule written beforehand (at least 80% caught, at most 3% false alarms) says GO. A last check scans every commit for
text from the private mails before it is published.

## What it cannot tell

- One mailbox, one academic field, English, first messages. Replies and automatic mail were not part of the test.
- No human mail after 2022 was tested, because its author cannot be known. If people now write differently, some
  of them may be flagged wrongly.
- It flags polished drafts, so a flag does not separate "written by AI" from "corrected by AI".
- No rewriter has queried it. On texts rewritten sentence by sentence against the released desklib, it catches 5.3%
  ([`results/v2-vs-email.md`](../results/v2-vs-email.md)).
- A flag is not proof about a person.

## Do it again

```bash
detbench email extract        # human mails, from notmuch
detbench email generate       # AI emails, from the invented briefs
detbench email shortcuts      # must pass before training
detbench email prepare        # files for the GPU host
tools/gpu_email.sh check      # on the GPU host: 0 epochs reproduces the released model
TRAIN_ARGS="--amp fp16 --micro 4 --checkpointing" tools/gpu_email.sh run 20261222
detbench email report         # results/email-finetune.md
detbench email leak-check main..HEAD
```

To score the mail received in a period, with 2022 as the reference for false alarms:

```bash
detbench email inbox-prepare --since 2026-11-26 --until 2026-12-26
python gpu_email_score.py texts.jsonl model-20261222 scores-20261222.jsonl    # on the GPU host, next to gpu_score.py
detbench email inbox-report   # aggregates only
```

Quoted history is removed by [our fork of talon](https://github.com/monperrus/talon) before `normalize`. On 288 real replies held out for
a comparison of tools it left quoted text in 11.5% and removed new text in 0.4% (`_email.unquoted`: 14.2% and 0.4%). `inbox-prepare` therefore stores the share of each reply that is in earlier messages of its thread, and the
report also counts the replies with and without quoted text left (`reply_clean`, `reply_quoted`, `reply_unknown`: no earlier message at hand).

To list the unread mails from people that look most LLM-written, on the operator's screen only (it shows subjects):

```bash
detbench email unread-top --gpu-host HOST    # or DETBENCH_GPU_HOST; ~/detbench-emails there holds the model and gpu_email_score.py
```
