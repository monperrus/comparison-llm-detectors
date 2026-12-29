"""Score texts with the open-source detectors of the pre-registration, on gpu1.

Standalone: reads texts JSONL ({"sha", "text"}), appends {"sha", "detector", "score"} rows to OUT
(resumable). Every score is oriented so that higher = more likely AI-generated.

    python gpu_score.py --texts texts.jsonl --out scores.jsonl [--detectors falcon,desklib,...]

Detector groups (one model load each):
  falcon       Binoculars (official metrics, Falcon-7b observer / Falcon-7b-instruct performer,
               512 observed tokens), Fast-DetectGPT (official analytic criterion, falcon-7b sampling /
               falcon-7b-instruct scoring, the defaults of scripts/local_infer.py), log-likelihood and
               log-rank under Falcon-7b.
  desklib      desklib/ai-text-detector-v1.01 (model-card class, max_len 768).
  superannotate SuperAnnotate/ai-detector (official package, with its preprocessing).
  radar        TrustSafeAI/RADAR-Vicuna-7B, a RoBERTa-large classifier (P(AI) = softmax(logits)[0]).
  openai       openai-community/roberta-large-openai-detector (P(fake) = softmax(logits)[0]).
  desklib-defended  desklib fine-tuned on best-of-N texts (gpu_defend.py), from DEFENDED_MODEL
               (default ~/detbench/defender/model); not in the default --groups.
  desklib-defended-logit  the same model's logit, before the sigmoid; not in the default --groups.

Official code is expected under EXT (default ~/detbench/ext): Binoculars at
c8ae2f90d50ee696418bc71d8d9e5020e5f9d7b8, fast-detect-gpt at 971b05202bac2bb504d60c0ac0812fea7a8f7c82,
generated_text_detector at dbd6317968d144291192a2baf33e11df4e6cdf65 (see tools/gpu_setup.sh).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

EXT = Path(os.environ.get("EXT", Path.home() / "detbench" / "ext"))
GROUPS = ("falcon", "desklib", "superannotate", "radar", "openai")
DETECTORS = {
    "falcon": ("binoculars", "fastdetectgpt", "loglik", "logrank"),
    "desklib": ("desklib",),
    "superannotate": ("superannotate",),
    "radar": ("radar",),
    "openai": ("roberta_openai",),
    "desklib-defended": ("desklib-defended",),
    "desklib-defended-logit": ("desklib-defended-logit",),
}


def falcon_scorer() -> Callable[[str], dict[str, float]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    os.environ["MPLBACKEND"] = "agg"  # a Jupyter kernel passes on its inline backend, which the venv lacks
    sys.path.insert(0, str(EXT / "Binoculars"))
    sys.path.insert(0, str(EXT / "fast-detect-gpt" / "scripts"))
    from binoculars.metrics import entropy, perplexity  # official
    from fast_detect_gpt import get_sampling_discrepancy_analytic  # official

    kw = {"torch_dtype": torch.bfloat16, "device_map": {"": "cuda:0"}}
    obs = AutoModelForCausalLM.from_pretrained("tiiuae/falcon-7b", **kw).eval()
    perf = AutoModelForCausalLM.from_pretrained("tiiuae/falcon-7b-instruct", **kw).eval()
    tok = AutoTokenizer.from_pretrained("tiiuae/falcon-7b")
    if not tok.pad_token:
        tok.pad_token = tok.eos_token

    @torch.inference_mode()
    def score(text: str) -> dict[str, float]:
        # Binoculars, as Binoculars.compute_score: 512 observed tokens, ppl under the performer,
        # cross-perplexity observer->performer; low = AI, so negated.
        enc = tok([text], return_tensors="pt", truncation=True, max_length=512,
                  return_token_type_ids=False).to("cuda:0")
        o_log, p_log = obs(**enc).logits, perf(**enc).logits
        ppl = perplexity(enc, p_log)
        x_ppl = entropy(o_log.to("cuda:0"), p_log.to("cuda:0"), enc.to("cuda:0"), tok.pad_token_id)
        bino = float((ppl / x_ppl)[0])
        # Fast-DetectGPT, as FastDetectGPT.compute_crit: full text, ref = sampling (falcon-7b),
        # score = scoring (falcon-7b-instruct).
        enc = tok(text, truncation=True, return_tensors="pt", padding=True,
                  return_token_type_ids=False).to("cuda:0")
        labels = enc.input_ids[:, 1:]
        l_ref, l_score = obs(**enc).logits[:, :-1], perf(**enc).logits[:, :-1]
        fdg = float(get_sampling_discrepancy_analytic(l_ref, l_score, labels))
        # Baselines under the observer (falcon-7b).
        lp = torch.log_softmax(l_ref.float(), -1)
        ll = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        rank = (lp > ll.unsqueeze(-1)).sum(-1) + 1
        return {"binoculars": -bino, "fastdetectgpt": fdg, "loglik": float(ll.mean()),
                "logrank": -float(torch.log(rank.float()).mean())}

    return score


DESKLIB = "desklib/ai-text-detector-v1.01"
DEFENDED = Path(os.environ.get("DEFENDED_MODEL", Path.home() / "detbench" / "defender" / "model"))
MAX_LEN = 768


def desklib_model(name: str | Path = DESKLIB):  # type: ignore[no-untyped-def]
    """(tokenizer, model) of desklib's model-card class: DeBERTa-v3 encoder, mean pooling, one linear head; the
    model returns one logit per text (sigmoid = P(AI)). `name`: the released model or a fine-tuned directory."""
    from torch import nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer, PreTrainedModel

    class DesklibAIDetectionModel(PreTrainedModel):  # from the model card
        config_class = AutoConfig

        def __init__(self, config):  # type: ignore[no-untyped-def]
            super().__init__(config)
            self.model = AutoModel.from_config(config)
            self.classifier = nn.Linear(config.hidden_size, 1)
            self.post_init()  # model card: init_weights(), renamed in transformers 5

        def forward(self, input_ids, attention_mask=None):  # type: ignore[no-untyped-def]
            h = self.model(input_ids, attention_mask=attention_mask)[0]
            m = attention_mask.unsqueeze(-1).expand(h.size()).float()
            return self.classifier((h * m).sum(1) / m.sum(1).clamp(min=1e-9))

    return AutoTokenizer.from_pretrained(str(name)), DesklibAIDetectionModel.from_pretrained(str(name))


def _desklib_scorer(name: str | Path, key: str, logit: bool = False) -> Callable[[str], dict[str, float]]:
    import torch

    tok, model = desklib_model(name)
    model = model.to("cuda:0").eval()

    @torch.inference_mode()
    def score(text: str) -> dict[str, float]:
        e = tok(text, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt").to("cuda:0")
        out = model(e["input_ids"], e["attention_mask"])
        return {key: float((out if logit else torch.sigmoid(out)).item())}

    return score


def desklib_scorer() -> Callable[[str], dict[str, float]]:
    return _desklib_scorer(DESKLIB, "desklib")


def defended_scorer() -> Callable[[str], dict[str, float]]:
    """desklib fine-tuned on best-of-N texts (gpu_defend.py train), from DEFENDED_MODEL."""
    return _desklib_scorer(DEFENDED, "desklib-defended")


def defended_logit_scorer() -> Callable[[str], dict[str, float]]:
    """The fine-tuned desklib's logit: P(AI) saturates near 1 in single precision, the logit does not."""
    return _desklib_scorer(DEFENDED, "desklib-defended-logit", logit=True)


def superannotate_scorer() -> Callable[[str], dict[str, float]]:
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    sys.path.insert(0, str(EXT / "generated_text_detector"))
    from generated_text_detector.utils.model.roberta_classifier import RobertaClassifier
    from generated_text_detector.utils.preprocessing import preprocessing_text

    name = "SuperAnnotate/ai-detector"
    model = RobertaClassifier.from_pretrained(name).to("cuda:0").eval()
    tok = AutoTokenizer.from_pretrained(name)

    @torch.inference_mode()
    def score(text: str) -> dict[str, float]:
        t = tok(preprocessing_text(text), add_special_tokens=True, max_length=512, padding="longest",
                            truncation=True, return_token_type_ids=True, return_tensors="pt").to("cuda:0")
        _, logits = model(**t)
        # model card: tok.encode_plus(...) with the same arguments (removed in transformers 5)
        return {"superannotate": float(F.sigmoid(logits).squeeze(1).item())}

    return score


def _seqcls_scorer(name: str, key: str, ai_index: Callable[[dict], int]) -> Callable[[str], dict[str, float]]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, torch_dtype=torch.bfloat16).to("cuda:0").eval()
    idx = ai_index(model.config.id2label)

    @torch.inference_mode()
    def score(text: str) -> dict[str, float]:
        e = tok(text, truncation=True, max_length=512, return_tensors="pt").to("cuda:0")
        return {key: float(torch.softmax(model(**e).logits.float(), -1)[0, idx])}

    return score


def radar_scorer() -> Callable[[str], dict[str, float]]:
    # index 0 = AI, as in the authors' Space app.py (checked on its example texts, fp32 = bf16)
    return _seqcls_scorer("TrustSafeAI/RADAR-Vicuna-7B", "radar", lambda _: 0)


def openai_scorer() -> Callable[[str], dict[str, float]]:
    # config has no id2label; OpenAI's detector/server.py reads `fake, real = probs`: index 0 = AI
    # (checked: mean P(index 0) = 0.987 on GPT-2 XL k40 outputs, 0.05 on WebText, 40 texts each)
    return _seqcls_scorer("openai-community/roberta-large-openai-detector", "roberta_openai", lambda _: 0)


SCORERS = {"falcon": falcon_scorer, "desklib": desklib_scorer, "superannotate": superannotate_scorer,
           "radar": radar_scorer, "openai": openai_scorer, "desklib-defended": defended_scorer,
           "desklib-defended-logit": defended_logit_scorer}


def _read(p: Path) -> Iterator[dict]:
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--texts", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    a.add_argument("--groups", default=",".join(GROUPS))
    args = a.parse_args()
    texts = {r["sha"]: r["text"] for r in _read(args.texts)}
    done = {(r["sha"], r["detector"]) for r in _read(args.out)}
    for g in args.groups.split(","):
        todo = [s for s in texts if any((s, d) not in done for d in DETECTORS[g])]
        if not todo:
            continue
        score = SCORERS[g]()
        with args.out.open("a") as f:
            for s in todo:
                for det, v in score(texts[s]).items():
                    f.write(json.dumps({"sha": s, "detector": det, "score": v}) + "\n")
                f.flush()
        del score
        import torch

        torch.cuda.empty_cache()
        print(f"{g}: scored {len(todo)} texts", flush=True)


if __name__ == "__main__":
    main()
