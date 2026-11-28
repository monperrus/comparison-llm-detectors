# Pre-registration: open-source detectors of fully AI-generated English text (2026 generators)

Committed before any detector scores a corpus text. Deviations are recorded as dated amendments at the end of this file, never by editing the sections above them.

## Question
Which freely available (open-weight / open-source) detector best separates human-written English text from text **fully generated** by current LLMs, at a false-positive rate low enough to be usable (1%)?

## Data
- **Human (label 0):** public texts written before 2022-11-30 (ChatGPT release), 120 documents per domain, sampled uniformly at random with seed 20261128:
  1. arXiv CS abstracts (arXiv metadata, submitted 2018–2021);
  2. ICLR 2018–2021 official peer reviews (OpenReview public API);
  3. native student argumentative essays (PERSUADE 2.0);
  4. non-native learner essays (TOEFL essays released by Liang et al. 2023, completed with ELLIPSE if fewer than 120 are available);
  5. Wikipedia article prose (2022-03-01 English dump).
- **AI (label 1), fully generated:** for each human document H, one text per generator. Input to the generator: the domain's task (e.g. "write the abstract of a paper", "write an ICLR review of this paper", the essay's prompt) + title + a one-sentence content brief of H produced by claude-haiku; H itself is never shown to the generator. Target length: the word count of H. No post-editing.
- **Generators (6, 5 families):** claude-haiku-4.5 and claude-sonnet-5 (via `best-effort-completions` backends); on gpu1: Llama-3.3-70B-Instruct-FP8, Qwen3.6-27B, gemma-3-27b-it, gpt-oss-20b. Sampling: each model's default temperature, max 1,200 output tokens. Empty, refused or truncated generations are regenerated once, then dropped (and the count is reported).
- **Length:** texts are scored at their full length (capped at 600 words), and again truncated at a sentence boundary to 50, 150 and 300 words when they are long enough.

## Detectors
- Zero-shot: Binoculars (Falcon-7b / Falcon-7b-instruct, as in the paper); Fast-DetectGPT (the official repo's default sampling/scoring models); mean log-likelihood and mean log-rank under Falcon-7b (baselines).
- Supervised classifiers: desklib/ai-text-detector-v1.01; SuperAnnotate/ai-detector; TrustSafeAI/RADAR-Vicuna-7B; openai-community/roberta-large-openai-detector (2019 baseline, expected to be weak).
- LLM-as-judge: claude-haiku-4.5 asked for a probability in [0, 1] that the text is AI-generated (fixed prompt in the repository).

Each detector produces a continuous score, oriented so that higher = more likely AI.

## Metrics
- **Primary:** TPR at FPR = 1% (TPR@1%), on texts truncated to 300 words, all domains and generators pooled. The threshold is the 99th percentile of the detector's scores on human texts, estimated with 2-fold cross-fitting over human documents (fit on one half, evaluate FPR and TPR on the other half, swap, average).
- **Secondary:** AUROC; TPR@1% per length, per domain and per generator; per-domain FPR at the pooled threshold.
- **Uncertainty:** 95% cluster-bootstrap confidence intervals (10,000 resamples; the cluster is a human document together with its AI counterparts).

## Hypotheses (predictions)
- **H1:** the detector with the highest TPR@1% is a zero-shot method (Binoculars or Fast-DetectGPT), not a supervised classifier.
- **H2:** for every detector, TPR@1% at 50 words is at least 20 percentage points lower than at 300 words.
- **H3:** for Binoculars, Fast-DetectGPT and log-likelihood, FPR on non-native essays is higher than FPR on native student essays, at the pooled threshold (the 95% CI of the difference excludes 0).
- **H4:** Binoculars has a higher TPR@1% on gemma-3-27b-it and Llama-3.3-70B text than on claude-sonnet-5 text.
- **H5:** the LLM-as-judge has a lower TPR@1% than the best zero-shot detector.

## Decision rule
- Detector A **beats** detector B iff the 95% cluster-bootstrap CI of TPR@1%(A) − TPR@1%(B) excludes 0, on the primary setting.
- The **recommended set** = the detectors that no other detector beats. A set with several members is reported as a tie, never broken by point estimates.
- A hypothesis is **supported** when the stated difference is in the predicted direction with a 95% CI excluding 0, **refuted** when the CI is entirely on the other side, and **inconclusive** otherwise.

## Instrument validation (before scoring the corpus)
Each detector must score a known-AI text (claude-sonnet-5 output) above a known-human text (pre-1950 public-domain prose) and give the same score twice on the same 40-word text. A detector that fails is excluded and the reason is reported.

## Known threats
- Pre-2022 human texts may be in the training sets of the supervised detectors and the scoring LMs, which would underestimate their FPR on new human text.
- Binoculars' scoring models and gemma/Llama generators share pretraining data → possible favourable bias (tested by H4).
- The brief (one sentence by claude-haiku) carries topic, not style; residual leakage from H is possible but symmetric across generators.

## Amendment 1 (2026-11-28, before any generation or scoring)
- The generator named `claude-sonnet-5` above is `claude-sonnet-5-5`; H4 refers to it.
- Generator set widened from 6 to 9 models (7 families), because more backends of `~/bin/best-effort-completions.py --model` work than first checked: add `gpt-5.6-terra` (OpenAI), `kimi-k3` (Moonshot) and `azure/deepseek-flash` (DeepSeek V4 Flash). Reasoning models get `max_tokens` 4,000 so their reasoning does not eat the answer. AI texts: 600 × 9 = 5,400.

## Amendment 2 (2026-11-28, before any generation or scoring)
Found while building the human corpus (`detbench corpus`):
- **ICLR reviews** come from the Hugging Face mirror `JerMa88/ICLR_Peer_Reviews_2021` (raw OpenReview API records), because the OpenReview API now requires a browser challenge. Only ICLR 2021 is available there (reviews written in 2020, last modified before 2022-11-30); one review per paper.
- **PERSUADE 2.0** comes from the Hugging Face mirror `ruudra1/PERSUADE` (the official CSV files), because Zenodo refuses automated downloads. Native = `ell_status == "No"`.
- **Non-native domain = 120 ELLIPSE essays** (English learners, grades 8-12), not TOEFL + ELLIPSE. Reason: Liang's TOEFL essays have a median of about 100 words against about 380 for the native essays, so H3 would compare lengths, not writers. ELLIPSE and PERSUADE come from the same research group and the same school setting.
- **The 91 TOEFL essays** become a human-only set (`toefl`, no AI counterpart) for the Liang replication: FPR at the 50-word threshold calibrated on the pooled human texts of the 5 domains.
- **Minimum lengths**, so that every document reaches its length bucket: arXiv abstracts ≥ 150 words; other domains ≥ 330 words. Human texts are capped at 700 words at a sentence boundary; the full-length condition is still capped at 600 words.
- **Truncation rule:** whole sentences from the start, total within [0.8, 1.2] × bucket; a text that cannot meet it is excluded from that bucket and the count is reported.
- **Primary setting** = the 300-word bucket over iclr, essay_native, essay_nonnative and wikipedia. arXiv abstracts cannot reach 300 words; they enter the 50- and 150-word buckets. H3 is evaluated in the primary setting.
- **Wikipedia** articles are sampled from the first of the 41 shards of the 2022-03-01 dump (shard order follows article id, so older articles are over-represented). Listed as a threat.

## Amendment 3 (2026-11-28, before any scoring): how each verdict is computed
Implemented in `detbench/_analysis.py`; a bootstrap replicate resamples human documents (with their AI counterparts) and re-runs the cross-fitting, so every difference below is paired.
- **LLM-as-judge** scores only the 300-word units (quota of the free plan); it appears in the primary setting and H5, not in the per-length results.
- **Recommended set:** computed in the primary setting over all 9 detectors.
- **H1:** supported if every member of the recommended set is Binoculars or Fast-DetectGPT; refuted if none is; inconclusive otherwise.
- **H2:** per detector, Δ = TPR@1%(300 words) − TPR@1%(50 words), both over the 4 primary domains (arXiv excluded from both so the comparison is paired). Supported if the 95% CI of Δ lies above 0.20, refuted if below 0.20, inconclusive otherwise; reported per detector, and H2 holds overall if supported for every detector.
- **H3:** per detector (Binoculars, Fast-DetectGPT, log-likelihood), Δ = FPR(essay_nonnative) − FPR(essay_native), at the threshold calibrated (1% FPR) on all human units of the primary setting; supported if the CI of Δ is above 0, refuted if below, inconclusive otherwise.
- **H4:** Δ = Binoculars TPR@1% on (gemma-3-27b-it ∪ Llama-3.3-70B) texts − on claude-sonnet-5-5 texts, same human texts and thresholds; verdict as H3.
- **H5:** Δ = TPR@1%(best of Binoculars, Fast-DetectGPT by point estimate) − TPR@1%(LLM-as-judge), primary setting; verdict as H3.
- **Liang replication:** FPR of each detector on the 91 TOEFL essays truncated to 50 words, at the threshold calibrated on all human units of the 5 domains at 50 words; reported with a bootstrap CI over essays, no verdict.

## Amendment 4 (2026-11-28, before any scoring): gpt-oss retry budget
On the first pass, 299 of 600 gpt-oss-20b generations hit the 4,000-token limit inside the reasoning channel (the model counts the words of its draft one by one) and produced no answer. Dropping them after a retry with the same budget would keep only the texts where it did not count, a selection bias. The single pre-registered retry of an empty generation therefore uses a 16,000-token budget (context 20,480) for every generator; texts still empty after it are dropped and counted. Quota or network failures of API backends are not generation attempts: they are retried until the quota resets.
