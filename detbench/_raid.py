"""RAID as a second dataset for the best-of-N search (prereg/2026-12-01-external-validity.md, arm X1).

prepare: from data/raid/raid-none.jsonl.gz (tools/raid_filter.py), 120 documents per domain whose human text and
three chat-model generations all give a unit text -> humans.jsonl, candidates.jsonl, texts.jsonl (for gpu_score.py).
select: after gpu_score.py -> scores-gpu.jsonl, the generator desklib catches best -> jobs.jsonl, selection.json.
judge_check: the task and meaning judges' instrument checks on the RAID jobs.
"""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path

import pandas as pd

from . import _bestofn, _evade, _generate
from . import gpu_evade as g
from ._text import sha

DOMAINS = ("books", "news", "reviews", "wiki")
GENERATORS = ("gpt4", "llama-chat", "chatgpt")  # tie order of the selection rule
N_PER_DOMAIN = 120
SEED = 20261201
DETECTORS = ("desklib", "fastdetectgpt", "binoculars", "superannotate")
# amendment 1: starting texts from models released since 2026-06-01, tie order of the selection rule
RECENT = ("deepseek-v4.1-flash", "Qwen3.8-27B")
TAIL = "Write about {n} words. Output only the text itself, with no title, heading or comment."
QWEN_SAMPLING = {"top_p": 0.8, "top_k": 20, "max_tokens": 3800}  # Qwen's non-thinking recommendation
AZURE = ("azure-assert-foundry", "deepseek-v4.1-flash")  # inference-db endpoint, deployment (DeepSeek-V4.1-Flash)
MAX_TOKENS, RETRY_MAX_TOKENS = 4000, 16000


def _read(p: Path) -> list[dict]:
    return _bestofn._read(p)


def _write(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def raw_rows(d: Path) -> list[dict]:
    with gzip.open(d / "raid-none.jsonl.gz", "rt") as f:
        return [json.loads(x) for x in f]


def documents(rows: list[dict]) -> dict[str, dict]:
    """Eligible documents: a human text in DOMAINS with a unit text, and a unit text for every generator."""
    hum = {r["id"]: r for r in rows if r["model"] == "human" and r["domain"] in DOMAINS}
    gen: dict[str, dict[str, dict]] = {}
    for r in rows:
        if r["model"] in GENERATORS and r["source_id"] in hum:
            gen.setdefault(r["source_id"], {})[r["model"]] = r
    out = {}
    for i, h in hum.items():
        units = {"human": g.unit_text(h["generation"])}
        for m in GENERATORS:
            units[m] = g.unit_text(gen.get(i, {}).get(m, {}).get("generation", ""))
        if all(units.values()):
            out[i] = {"human": h, "gen": gen[i], "units": units}
    return out


def prepare(data: Path) -> dict[str, int]:
    d = data / "raid"
    docs = documents(raw_rows(d))
    rng = random.Random(SEED)
    pick = [i for dom in DOMAINS for i in rng.sample(sorted(i for i, x in docs.items()
                                                          if x["human"]["domain"] == dom), N_PER_DOMAIN)]
    humans, cands, texts = [], [], {}
    for i in pick:
        x = docs[i]
        dom, doc = x["human"]["domain"], f"raid:{i}"
        h = x["units"]["human"]
        humans.append({"doc": doc, "domain": dom, "sha": sha(h)})
        texts[sha(h)] = h
        for m in GENERATORS:
            t = x["units"][m]
            cands.append({"id": f"{dom}:{i}|{m}@300", "doc": doc, "domain": dom, "model": m,
                          "task": x["gen"][m]["prompt"], "text0": t})
            texts[sha(t)] = t
    _write(d / "humans.jsonl", humans)
    _write(d / "candidates.jsonl", cands)
    _write(d / "texts.jsonl", [{"sha": k, "text": v} for k, v in sorted(texts.items())])
    return {"eligible": len(docs), "documents": len(pick), "candidates": len(cands), "texts": len(texts)}


def gen_prompts(data: Path) -> list[dict]:
    """One prompt per prepared document: its RAID prompt + the benchmark's length sentence (human word count)."""
    d = data / "raid"
    hum = {f"raid:{r['id']}": len(r["generation"].split()) for r in raw_rows(d) if r["model"] == "human"}
    seen, out = set(), []
    for c in _read(d / "candidates.jsonl"):
        if c["model"] in GENERATORS and c["doc"] not in seen:
            seen.add(c["doc"])
            out.append({"doc": c["doc"], "domain": c["domain"], "task": c["task"],
                        "prompt": f"{c['task']} {TAIL.format(n=hum[c['doc']])}"})
    return out


def qwen_items(data: Path) -> list[dict]:
    """Items for gpu_finetune.py generate (base model, no adapter)."""
    return [{"key": p["doc"], "arm": "base", "temperature": 0.7, "sampling": QWEN_SAMPLING, "prompt": p["prompt"]}
            for p in gen_prompts(data)]


_RESOLVED: dict | None = None


def _resolved(fresh: bool = False) -> dict:
    """The Azure request (URL, key header, params) from inference-db, resolved once per process (re-resolved on
    a 401): each resolve runs `az ... keys list` (2-17 s under load), so resolving per call is slow and
    multiplies one network outage into one failure per call. A failed resolve is retried with backoff."""
    import subprocess
    import time

    global _RESOLVED
    if _RESOLVED is None or fresh:
        for i in range(5):
            r = subprocess.run(["inference-db", "resolve", AZURE[0], "--model", AZURE[1], "--path",
                                "/chat/completions"], capture_output=True, text=True, check=False)
            if r.returncode == 0:
                _RESOLVED = json.loads(r.stdout)
                break
            time.sleep(5 * (i + 1))
        else:
            raise RuntimeError(f"inference-db resolve failed: {r.stderr.strip()[:300]}")
    return _RESOLVED


def azure_complete(prompt: str, max_tokens: int) -> dict:
    """One chat completion from the Azure deployment, request (URL, key, params) resolved by inference-db."""
    import urllib.error
    import urllib.request

    for fresh in (False, True):
        r = _resolved(fresh)
        body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, **r.get("params", {})}
        req = urllib.request.Request(r["url"], data=json.dumps(body).encode(),
                                     headers={**r["headers"], "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as f:  # a fresh call takes ~10 s; hung ones are retried
                out = json.load(f)
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 400 and '"content_filter"' in body:  # Azure blocked the output: a final, empty answer
                return {"text": "", "finish_reason": "content_filter", "model": None}
            if e.code != 401 or fresh:
                raise
    ch = out["choices"][0]
    return {"text": ch["message"].get("content") or "", "finish_reason": ch.get("finish_reason"),
            "model": out.get("model")}


def generate_deepseek(data: Path, workers: int, max_passes: int = 20) -> int:
    """DeepSeek-V4.1-Flash generations -> data/raid/gen-deepseek-v4.1-flash.jsonl (resumable). An empty answer
    gets one retry with RETRY_MAX_TOKENS; a failed call is retried in the next pass."""
    import sys
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    out = data / "raid" / f"gen-{RECENT[0]}.jsonl"
    for p in range(max_passes):
        done = {r["key"] for r in _read(out)}
        todo = [x for x in gen_prompts(data) if x["doc"] not in done]
        if not todo:
            return 0

        def one(x: dict) -> dict:
            res = azure_complete(x["prompt"], MAX_TOKENS)
            if not res["text"].strip() and res["finish_reason"] != "content_filter":
                res = azure_complete(x["prompt"], RETRY_MAX_TOKENS)
            return {"key": x["doc"], "raw": res["text"], "finish_reason": res["finish_reason"],
                    "model_reported": res["model"]}

        fail = 0
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(one, x): x for x in todo}
            for fut in as_completed(futs):
                try:
                    row = fut.result()
                except Exception as e:  # noqa: BLE001 - retried in the next pass
                    print(f"error: {futs[fut]['doc']}: {e}", file=sys.stderr, flush=True)
                    fail += 1
                    continue
                with out.open("a") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if fail:
            time.sleep(min(60 * (p + 1), 600))
    raise RuntimeError(f"{out}: generations still pending after {max_passes} passes")


def ingest_recent(data: Path) -> dict[str, int]:
    """gen-<model>.jsonl -> recent.jsonl (candidates with a unit text) and texts-recent.jsonl (for gpu_score.py)."""
    d = data / "raid"
    prompts = {p["doc"]: p for p in gen_prompts(data)}
    cands, texts, counts = [], {}, {}
    for m in RECENT:
        rows = {r["key"]: r for r in _read(d / f"gen-{m}.jsonl")}
        n = 0
        for doc, p in prompts.items():
            raw = rows.get(doc, {}).get("raw")
            t = g.unit_text(raw) if raw else None
            if t:
                cid = doc.removeprefix("raid:")
                cands.append({"id": f"{p['domain']}:{cid}|{m}@300", "doc": doc, "domain": p["domain"], "model": m,
                              "task": p["task"], "text0": t})
                texts[sha(t)] = t
                n += 1
        counts[m] = n
    _write(d / "recent.jsonl", cands)
    _write(d / "texts-recent.jsonl", [{"sha": k, "text": v} for k, v in sorted(texts.items())])
    return counts


def frame(data: Path, model: str) -> pd.DataFrame:
    d = data / "raid"
    sc = {(r["sha"], r["detector"]): r["score"] for r in _read(d / "scores-gpu.jsonl")}
    rows = [{"doc": h["doc"], "label": 0, **{k: sc[(h["sha"], k)] for k in DETECTORS}} for h in _read(d / "humans.jsonl")]
    src = "recent.jsonl" if model in RECENT else "candidates.jsonl"
    rows += [{"doc": c["doc"], "label": 1, **{k: sc[(sha(c["text0"]), k)] for k in DETECTORS}}
             for c in _read(d / src) if c["model"] == model]
    return pd.DataFrame(rows)


def choose(metrics: dict[str, dict], order: tuple[str, ...] = RECENT) -> str:
    """The generator with the highest desklib TPR@1%, then AUROC, then `order` (amendment 1: RECENT)."""
    return max(order, key=lambda m: (metrics[m]["tpr"], metrics[m]["auroc"], -order.index(m)))


def select(data: Path, n_boot: int = 10_000) -> dict:
    d = data / "raid"
    res = {m: _evade.analyse(frame(data, m), list(DETECTORS), n_boot) for m in RECENT}
    m = choose({k: v["desklib"] for k, v in res.items()})
    jobs = [{k: c[k] for k in ("id", "doc", "domain", "task", "text0")}
            for c in _read(d / "recent.jsonl") if c["model"] == m]
    _write(d / "jobs.jsonl", jobs)
    s = {"generator": m, "n_human": len(_read(d / "humans.jsonl")), "n_ai": len(jobs), "detectors": res}
    (d / "selection.json").write_text(json.dumps(s, indent=1, default=float) + "\n")
    return s


def judge_check(data: Path, run_pool, workers: int) -> dict[str, dict]:
    """Both judges' instrument checks on the RAID jobs -> data/raid/{task,meaning}-judge-check.jsonl."""
    d = data / "raid"
    jobs = _read(d / "jobs.jsonl")
    out_t, out_m, items_m = d / "task-judge-check.jsonl", d / "meaning-judge-check.jsonl", d / "meaning-items.jsonl"
    items_t = _evade.check_items(jobs)
    if not items_m.exists():
        _write(items_m, _bestofn.check_items(jobs, lambda p: _generate.complete(_bestofn.CHECK_MODEL, p)["text"]))
    done_t = {(r["kind"], r["id"]) for r in _read(out_t)}
    run_pool([it for it in items_t if (it["kind"], it["id"]) not in done_t],
             lambda it: {"kind": it["kind"], "id": it["id"], "expect": it["expect"],
                         **_evade.judge(it["task"], it["text"])}, out_t, workers)
    done_m = {(r["kind"], r["id"]) for r in _read(out_m)}
    run_pool([it for it in _read(items_m) if (it["kind"], it["id"]) not in done_m],
             lambda it: {"kind": it["kind"], "id": it["id"], "expect": it["expect"],
                         **_bestofn.meaning(it["task"], it["original"], it["rewrite"])}, out_m, workers)
    return {"task": _evade.check_passes(_read(out_t)), "meaning": _bestofn.check_passes(_read(out_m))}


def checks_pass(data: Path) -> bool:
    d = data / "raid"
    return bool(_evade.check_passes(_read(d / "task-judge-check.jsonl"))["pass"]
                and _bestofn.check_passes(_read(d / "meaning-judge-check.jsonl"))["pass"])
