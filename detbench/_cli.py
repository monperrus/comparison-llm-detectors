"""Command line: detbench fetch | corpus | briefs | generate | units | judge | score --check | report | evade | imitate | bestofn | learned | finetune | defend | attacks | querycost | raid | email."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import _corpus, _evade, _generate, _units
from ._text import sha, words


def data_dir() -> Path:
    return Path(os.environ.get("DETBENCH_DATA", Path.cwd() / "data"))


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def write_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    tmp.replace(p)


def cmd_fetch(args: argparse.Namespace) -> int:
    raw = data_dir() / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, url in _corpus.RAW_URLS.items():
        if not (raw / name).exists():
            subprocess.run(["curl", "-sSfL", "-o", str(raw / name), url], check=True)
            print(f"fetched {name}")
    return 0


def check_human(rows: list[dict]) -> list[str]:
    errs = []
    c = Counter(r["domain"] for r in rows)
    for d in _corpus.DOMAINS:
        if c[d] != _corpus.PER_DOMAIN:
            errs.append(f"{d}: {c[d]} rows, expected {_corpus.PER_DOMAIN}")
    if c["toefl"] != 91:
        errs.append(f"toefl: {c['toefl']} rows, expected 91")
    if len({r["id"] for r in rows}) != len(rows):
        errs.append("duplicate ids")
    for r in rows:
        if r["words"] < _corpus.MIN_WORDS[r["domain"]] or r["words"] > _corpus.MAX_WORDS:
            errs.append(f"{r['id']}: {r['words']} words")
    return errs


def cmd_corpus(args: argparse.Namespace) -> int:
    path = data_dir() / "human.jsonl"
    if not args.check:
        write_jsonl(path, list(_corpus.build(data_dir() / "raw")))
    rows = read_jsonl(path)
    errs = check_human(rows)
    for e in errs:
        print(f"error: {e}", file=sys.stderr)
    if args.json:
        stats = {d: sorted(r["words"] for r in rows if r["domain"] == d) for d in _corpus.DOMAINS + _corpus.EXTRA}
        print(json.dumps({d: {"n": len(v), "median_words": v[len(v) // 2] if v else None} for d, v in stats.items()}))
    return 1 if errs else 0


def _run_pool(jobs: list[dict], fn: Callable[[dict], dict | None], out: Path, workers: int) -> tuple[int, int]:
    """Run fn over jobs in threads, appending each result row to `out` as it lands (resumable)."""
    ok = fail = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f, ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(fn, j): j for j in jobs}
        for fut in as_completed(futs):
            try:
                row = fut.result()
            except Exception as e:  # noqa: BLE001 - one failed call must not stop the batch
                print(f"error: {futs[fut]['id']}: {e}", file=sys.stderr)
                fail += 1
                continue
            if row is not None:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                ok += 1
    return ok, fail


def cmd_briefs(args: argparse.Namespace) -> int:
    human = [r for r in read_jsonl(data_dir() / "human.jsonl") if r["domain"] in _corpus.DOMAINS]
    out = data_dir() / "briefs.jsonl"
    done = {r["id"] for r in read_jsonl(out)}
    todo = [r for r in human if r["id"] not in done][: args.limit]

    def one(r: dict) -> dict:
        res = _generate.complete(_generate.BRIEF_MODEL, _generate.brief_prompt(r), max_tokens=200)
        return {"id": r["id"], "brief": " ".join(res["text"].split()), "model": res["model"]}

    ok, fail = _run_pool(todo, one, out, args.workers)
    if ok or fail:
        print(json.dumps({"briefs_added": ok, "failed": fail, "total": len(done) + ok}))
    return 1 if fail else 0


def gen_jobs(models: list[str]) -> list[dict]:
    """One job per (human doc, generator) not yet in data/ai.jsonl."""
    human = {r["id"]: r for r in read_jsonl(data_dir() / "human.jsonl")}
    briefs = {r["id"]: r["brief"] for r in read_jsonl(data_dir() / "briefs.jsonl")}
    done = {r["id"] for r in read_jsonl(data_dir() / "ai.jsonl")}
    jobs = []
    for hid, brief in sorted(briefs.items()):
        for m in models:
            jid = f"{hid}|{m}"
            if jid not in done:
                jobs.append({"id": jid, "human_id": hid, "generator": m,
                             "domain": human[hid]["domain"],
                             "prompt": _generate.generation_prompt(human[hid], brief)})
    return jobs


def cmd_generate(args: argparse.Namespace) -> int:
    models = args.models.split(",") if args.models else list(_generate.API_GENERATORS)
    allowed = set(_generate.API_GENERATORS) | (set(_generate.GPU_GENERATORS) if args.prompts else set())
    unknown = set(models) - allowed
    if unknown:
        print(f"error: not a generator for this mode: {sorted(unknown)}", file=sys.stderr)
        return 2
    jobs = gen_jobs(models)[: args.limit]
    if args.prompts:
        for j in jobs:
            print(json.dumps(j, ensure_ascii=False))
        return 0

    rejects = data_dir() / "ai-rejects.jsonl"
    tries = Counter(r["id"] for r in read_jsonl(rejects))
    jobs = [j for j in jobs if tries[j["id"]] < 2]  # empty twice: dropped (pre-registration)

    def one(j: dict) -> dict | None:
        budget = _generate.RETRY_MAX_TOKENS if tries[j["id"]] else _generate.MAX_TOKENS
        try:
            res = _generate.complete(j["generator"], j["prompt"], max_tokens=budget)
        except _generate.EmptyGeneration as e:
            with rejects.open("a") as f:
                f.write(json.dumps({"id": j["id"], "max_tokens": budget, "error": str(e)}) + "\n")
            raise
        text = _generate.clean_generation(res["text"])
        return {**j, "model_reported": res["model"], "finish_reason": res["finish_reason"],
                "raw": res["text"], "text": text, "words": words(text)}

    ok, fail = _run_pool(jobs, one, data_dir() / "ai.jsonl", args.workers)
    if ok or fail:
        print(json.dumps({"generated": ok, "failed": fail}))
    return 1 if fail else 0


GPU_DETECTORS = ("binoculars", "fastdetectgpt", "loglik", "logrank", "desklib", "superannotate", "radar",
                 "roberta_openai")
JUDGE = "llm_judge"


def cmd_units(args: argparse.Namespace) -> int:
    ai = read_jsonl(data_dir() / "ai.jsonl") + read_jsonl(data_dir() / "ai-gpu.jsonl")  # API + gpu1 generators
    us = _units.units(read_jsonl(data_dir() / "human.jsonl"), ai)
    write_jsonl(data_dir() / "units.jsonl", [{k: v for k, v in u.items() if k != "text"} for u in us])
    texts = {u["sha"]: u["text"] for u in us}
    write_jsonl(data_dir() / "texts.jsonl", [{"sha": s, "text": t} for s, t in sorted(texts.items())])
    if args.json:
        c = Counter((u["label"], u["length"]) for u in us)
        print(json.dumps({"units": len(us), "texts": len(texts),
                          "by_label_length": {f"{lab}@{n}": k for (lab, n), k in sorted(c.items())}}))
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    us = [u for u in read_jsonl(data_dir() / "units.jsonl") if u["length"] in args.lengths.split(",")]
    texts = {r["sha"]: r["text"] for r in read_jsonl(data_dir() / "texts.jsonl")}
    out = data_dir() / "scores-judge.jsonl"
    done = {r["sha"] for r in read_jsonl(out)}
    todo = sorted({u["sha"] for u in us} - done)[: args.limit]

    def one(j: dict) -> dict:
        res = _generate.complete(_units.JUDGE_MODEL, _units.JUDGE_PROMPT.format(text=texts[j["id"]]), max_tokens=20)
        p = _units.parse_probability(res["text"])
        if p is None:
            raise _generate.LLMError(f"unparsable judge answer {res['text']!r}")
        return {"sha": j["id"], "detector": JUDGE, "score": p, "answer": res["text"], "model": res["model"]}

    ok, fail = _run_pool([{"id": s} for s in todo], one, out, args.workers)
    if ok or fail:
        print(json.dumps({"judged": ok, "failed": fail}))
    return 1 if fail else 0


def cmd_score(args: argparse.Namespace) -> int:
    """--check: every unit has a score for every detector (judge: only its lengths)."""
    us = read_jsonl(data_dir() / "units.jsonl")
    have = {(r["sha"], r["detector"]) for f in ("scores-gpu.jsonl", "scores-judge.jsonl")
            for r in read_jsonl(data_dir() / f)}
    missing: Counter[str] = Counter()
    for u in us:
        for d in GPU_DETECTORS:
            if (u["sha"], d) not in have:
                missing[d] += 1
        if u["length"] in args.judge_lengths.split(",") and (u["sha"], JUDGE) not in have:
            missing[JUDGE] += 1
    for d, n in sorted(missing.items()):
        print(f"missing: {d}: {n} units", file=sys.stderr)
    return 1 if missing else 0


def cmd_report(args: argparse.Namespace) -> int:
    from . import _report

    summary = _report.build(data_dir(), Path(args.out), n_boot=args.n_boot)
    if args.json:
        print(json.dumps({"recommended": summary["recommended"], "hypotheses": summary["hypotheses"]}))
    return 0


def _scores_map(*files: str) -> dict[tuple[str, str], float]:
    return {(r["sha"], r["detector"]): r["score"] for f in files for r in read_jsonl(data_dir() / f)}


def cmd_evade_jobs(args: argparse.Namespace) -> int:
    units = read_jsonl(data_dir() / "units.jsonl")
    t = _evade.target(units, _scores_map("scores-gpu.jsonl"))
    if abs(t - _evade.PREREG_TARGET) > 5e-5:
        print(f"error: target {t:.6f} differs from the pre-registered {_evade.PREREG_TARGET}", file=sys.stderr)
        return 1
    texts = {r["sha"]: r["text"] for r in read_jsonl(data_dir() / "texts.jsonl")}
    human = {r["id"]: r for r in read_jsonl(data_dir() / "human.jsonl")}
    briefs = {r["id"]: r["brief"] for r in read_jsonl(data_dir() / "briefs.jsonl")}
    rows = _evade.jobs(units, texts, human, briefs, t)
    write_jsonl(data_dir() / "evade" / "jobs.jsonl", rows)
    if args.json:
        print(json.dumps({"jobs": len(rows), "target": t}))
    return 0


def cmd_evade_judge_check(args: argparse.Namespace) -> int:
    out = _evade.judge_check_file(data_dir(), args.exp)
    out.parent.mkdir(parents=True, exist_ok=True)
    items = _evade.check_items(read_jsonl(data_dir() / "evade" / "jobs.jsonl"))
    done = {(r["kind"], r["id"]) for r in read_jsonl(out)}
    todo = [it for it in items if (it["kind"], it["id"]) not in done]

    def one(it: dict) -> dict:
        return {"kind": it["kind"], "id": it["id"], "expect": it["expect"], **_evade.judge(it["task"], it["text"])}

    _, fail = _run_pool(todo, one, out, args.workers)
    res = _evade.check_passes(read_jsonl(out))
    if args.json or not res["pass"]:
        print(json.dumps(res))
    return 1 if fail or not res["pass"] else 0


def cmd_evade_finals(args: argparse.Namespace) -> int:
    from . import _evade_api

    d = data_dir() / args.exp
    if not _evade.check_passes(read_jsonl(_evade.judge_check_file(data_dir(), args.exp)))["pass"]:
        print(f"error: the validity judge has not passed its instrument check (detbench evade judge-check --exp {args.exp})",
              file=sys.stderr)
        return 1
    job_rows = {j["id"]: j for j in read_jsonl(_evade_api.jobs_file(data_dir(), args.exp))}
    rounds, scores = _evade.read_state(d / "loop")
    cache_f = d / "validity.jsonl"
    cache = {(r["id"], r["round"]): r["valid"] for r in read_jsonl(cache_f)}

    def one(j: dict) -> dict:
        uid = j["id"]

        def is_valid(r: int) -> bool:
            if (uid, r) not in cache:
                v = _evade.judge(j["task"], rounds[uid][r]["text"])
                with cache_f.open("a") as f:  # one append per line: atomic enough across threads
                    f.write(json.dumps({"id": uid, "round": r, **v}, ensure_ascii=False) + "\n")
                cache[(uid, r)] = v["valid"]
            return cache[(uid, r)]

        c = _evade.final_choice(rounds[uid], scores.get(uid, {}), j["target"], is_valid)
        text = rounds[uid][c["round"]]["text"]
        return {"id": uid, "doc": j["doc"], "domain": j["domain"], **c, "desklib_loop": scores[uid][c["round"]],
                "rounds_run": max(rounds[uid]), "sha": sha(text), "text": text}

    missing = [u for u in job_rows if u not in rounds or 0 not in scores.get(u, {})]
    if missing:
        print(f"error: {len(missing)} units have no scored round 0 in {d / 'loop'}", file=sys.stderr)
        return 1
    tmp = d / "finals.part.jsonl"
    tmp.unlink(missing_ok=True)
    _, fail = _run_pool(list(job_rows.values()), one, tmp, args.workers)
    if fail:
        return 1
    rows = sorted(read_jsonl(tmp), key=lambda r: r["id"])
    write_jsonl(d / "finals.jsonl", rows)
    write_jsonl(d / "texts-final.jsonl", [{"sha": r["sha"], "text": r["text"]} for r in rows])
    tmp.unlink()
    if args.json:
        print(json.dumps({"finals": len(rows), "evaded": sum(r["evaded"] for r in rows)}))
    return 0


def cmd_evade_meaning(args: argparse.Namespace) -> int:
    from . import _loop_meaning

    if _loop_meaning.judge(data_dir(), _run_pool, args.workers):
        return 1
    s = _loop_meaning.build(data_dir(), Path(args.out), n_boot=args.n_boot)
    if args.json:
        print(json.dumps({k: {x: v[x] for x in ("kept", "evaded", "evaded_kept", "n")} for k, v in s["loops"].items()}))
    return 0


def cmd_evade_round1_texts(args: argparse.Namespace) -> int:
    d = data_dir() / args.exp
    rounds, _ = _evade.read_state(d / "loop")
    texts = {sha(t): t for u in rounds.values() if (t := u.get(1, {}).get("text"))}
    write_jsonl(d / "texts-round1.jsonl", [{"sha": s, "text": t} for s, t in sorted(texts.items())])
    if args.json:
        print(json.dumps({"round1_texts": len(texts)}))
    return 0


def cmd_evade_report(args: argparse.Namespace) -> int:
    from . import _report_evade

    summary = _report_evade.build(data_dir(), Path(args.out), exp=args.exp, n_boot=args.n_boot)
    if args.json:
        print(json.dumps({summary["hypothesis"]: summary["verdict"],
                          "desklib_auroc": summary["detectors"]["desklib"]["auroc"]}))
    return 0


def cmd_evade_api_loop(args: argparse.Namespace) -> int:
    from . import _evade_api

    _evade_api.run(data_dir(), args.exp, args.attacker, args.rounds, args.workers,
                   defended_model=args.defended_model)
    return 0


def cmd_imitate_rules(args: argparse.Namespace) -> int:
    from . import _imitate

    _, model, _ = _imitate.STEM[args.exp]
    r = _imitate.derive(data_dir(), model)
    out = data_dir() / args.exp / "rules.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=1) + "\n")
    print(r["text"])
    return 0


def cmd_imitate_run(args: argparse.Namespace) -> int:
    from . import _imitate

    _, model, _ = _imitate.STEM[args.exp]
    for arm in args.arms.split(","):
        _imitate.run_arm(data_dir(), args.exp, model, arm, args.workers)
    return 0


def cmd_imitate_finals(args: argparse.Namespace) -> int:
    from . import _imitate

    if not _evade.check_passes(read_jsonl(data_dir() / "evade" / "judge-check.jsonl"))["pass"]:
        print("error: the validity judge has not passed its instrument check (detbench evade judge-check)",
              file=sys.stderr)
        return 1
    rows = _imitate.finals(data_dir(), args.exp, _evade.judge, args.workers)
    if args.json:
        print(json.dumps(dict(Counter(f"{r['arm']}:{r['source']}" for r in rows))))
    return 0


def cmd_imitate_report(args: argparse.Namespace) -> int:
    from . import _imitate

    s = _imitate.build(data_dir(), Path(args.out), args.exp, args.n_boot)
    if args.json:
        print(json.dumps({"I1": s["I1"], "I2": s["I2"],
                          **{f"desklib_auroc_{a}": s["detectors"][a]["desklib"]["auroc"] for a in s["detectors"]}}))
    return 0


def cmd_bestofn_judge_check(args: argparse.Namespace) -> int:
    from . import _bestofn

    d = data_dir() / args.exp
    items_f, out = d / "judge-check-items.jsonl", d / "judge-check.jsonl"
    if not items_f.exists():
        jobs = read_jsonl(data_dir() / "evade" / "jobs.jsonl")
        items = _bestofn.check_items(jobs, lambda p: _generate.complete(_bestofn.CHECK_MODEL, p)["text"])
        write_jsonl(items_f, items)
    items = read_jsonl(items_f)
    done = {(r["kind"], r["id"]) for r in read_jsonl(out)}
    todo = [it for it in items if (it["kind"], it["id"]) not in done]

    def one(it: dict) -> dict:
        return {"kind": it["kind"], "id": it["id"], "expect": it["expect"],
                **_bestofn.meaning(it["task"], it["original"], it["rewrite"])}

    _, fail = _run_pool(todo, one, out, args.workers)
    res = _bestofn.check_passes(read_jsonl(out))
    if args.json or not res["pass"]:
        print(json.dumps(res))
    return 1 if fail or not res["pass"] else 0


def cmd_bestofn_run(args: argparse.Namespace) -> int:
    from . import _bestofn

    try:
        _bestofn.run(data_dir(), args.exp, args.workers, selector=args.selector, rewriter=args.rewriter,
                     dataset=args.dataset)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_bestofn_finals(args: argparse.Namespace) -> int:
    from . import _bestofn

    # the meaning judge's instrument check is the one of prereg/2026-11-30-bestofn.md, for every selector
    if not (_evade.check_passes(read_jsonl(data_dir() / "evade" / "judge-check.jsonl"))["pass"]
            and _bestofn.check_passes(read_jsonl(data_dir() / "bestofn-deepseek" / "judge-check.jsonl"))["pass"]):
        print("error: a validity judge has not passed its instrument check", file=sys.stderr)
        return 1
    if _bestofn.config_of(data_dir() / args.exp)["dataset"] == "raid":
        from . import _raid

        if not _raid.checks_pass(data_dir()):
            print("error: the judges have not passed their RAID instrument checks (detbench raid judge-check)",
                  file=sys.stderr)
            return 1
    rows = _bestofn.finals(data_dir(), args.exp, args.workers)
    if args.json:
        print(json.dumps({"finals": len(rows), "evaded": sum(r["evaded"] for r in rows)}))
    return 0


def cmd_bestofn_report(args: argparse.Namespace) -> int:
    from . import _bestofn

    s = _bestofn.build(data_dir(), Path(args.out), args.exp, args.n_boot)
    if args.json:
        print(json.dumps({s["hypothesis"]: s["verdict"], "desklib_auroc": s["detectors"]["desklib"]["auroc"],
                          "desklib_tpr": s["detectors"]["desklib"]["tpr"]}))
    return 0


def cmd_learned_optimize(args: argparse.Namespace) -> int:
    from . import _learned

    r = _learned.optimize(data_dir(), args.workers, args.domain)
    if args.json:
        print(json.dumps(r))
    return 0


def cmd_learned_fewshot(args: argparse.Namespace) -> int:
    from . import _learned

    ex = _learned.fewshot_examples(data_dir())
    (data_dir() / _learned.EXP / "fewshot.json").write_text(json.dumps(ex, indent=1, ensure_ascii=False) + "\n")
    if args.json:
        print(json.dumps({d: [e["id"] for e in v] for d, v in ex.items()}))
    return 0


def cmd_learned_run(args: argparse.Namespace) -> int:
    from . import _learned

    for arm in args.arms.split(","):
        _learned.run_eval(data_dir(), arm, args.workers)
    return 0


def cmd_learned_finals(args: argparse.Namespace) -> int:
    from . import _bestofn, _learned

    if not (_evade.check_passes(read_jsonl(data_dir() / "evade" / "judge-check.jsonl"))["pass"]
            and _bestofn.check_passes(read_jsonl(data_dir() / "bestofn-deepseek" / "judge-check.jsonl"))["pass"]):
        print("error: a validity judge has not passed its instrument check", file=sys.stderr)
        return 1
    rows = _learned.finals(data_dir(), args.workers)
    if args.json:
        print(json.dumps(dict(Counter(f"{r['arm']}:{r['source']}" for r in rows))))
    return 0


def cmd_learned_report(args: argparse.Namespace) -> int:
    from . import _learned

    s = _learned.build(data_dir(), Path(args.out), args.n_boot)
    if args.json:
        print(json.dumps({**{h: s[h] for h in ("L1", "L2", "L3", "L4", "L5", "L6")},
                          **{f"desklib_tpr_{a}": s["detectors"][a]["desklib"]["tpr"] for a in s["detectors"]}}))
    return 0


def cmd_finetune_prepare(args: argparse.Namespace) -> int:
    from . import _finetune

    n = _finetune.prepare(data_dir())
    if args.json:
        print(json.dumps(n))
    return 0


def cmd_finetune_check(args: argparse.Namespace) -> int:
    from . import _finetune

    c = _finetune.check(data_dir())
    if args.json:
        print(json.dumps(c))
    if not c["pass"]:
        print(f"error: C1 fails: {c}", file=sys.stderr)
        return 1
    return 0


def cmd_finetune_ingest(args: argparse.Namespace) -> int:
    from . import _finetune

    n = _finetune.ingest(data_dir())
    if args.json:
        print(json.dumps(n))
    return 0


def cmd_finetune_finals(args: argparse.Namespace) -> int:
    from . import _bestofn, _finetune

    if not (_evade.check_passes(read_jsonl(data_dir() / "evade" / "judge-check.jsonl"))["pass"]
            and _bestofn.check_passes(read_jsonl(data_dir() / "bestofn-deepseek" / "judge-check.jsonl"))["pass"]):
        print("error: a validity judge has not passed its instrument check", file=sys.stderr)
        return 1
    if not _finetune.check(data_dir())["pass"]:
        print("error: C1 (adapter applied) has not passed", file=sys.stderr)
        return 1
    rows = _finetune.finals(data_dir(), args.workers)
    if args.json:
        print(json.dumps(dict(Counter(f"{r['arm']}:{r['source']}" for r in rows))))
    return 0


def cmd_finetune_report(args: argparse.Namespace) -> int:
    from . import _finetune

    s = _finetune.build(data_dir(), Path(args.out), args.n_boot)
    if args.json:
        print(json.dumps({"F1": s["F1"], "F2": s["F2"],
                          **{f"desklib_tpr_{a}": s["detectors"][a]["desklib"]["tpr"] for a in s["detectors"]}}))
    return 0


def cmd_defend_prepare(args: argparse.Namespace) -> int:
    from . import _defender

    n = _defender.prepare(data_dir())
    print(json.dumps(n) if args.json else "\n".join(f"{k}: {v}" for k, v in n.items()))
    return 0


def cmd_defend_report(args: argparse.Namespace) -> int:
    from . import _defender

    s = _defender.build(data_dir(), Path(args.out), args.n_boot)
    n = _defender.selector_scores(data_dir())
    if args.json:
        print(json.dumps({"D1": s["D1"], "D2": s["D2"], "b2_scores": n,
                          **{f"defended_tpr_{ds}_{k}": x["desklib-defended"]["tpr"]
                             for ds, ks in s["finetuned"].items() for k, x in ks.items()}}))
    return 0


def cmd_defend_transfer_texts(args: argparse.Namespace) -> int:
    from . import _defense_transfer

    n = _defense_transfer.prepare(data_dir())
    if args.json:
        print(json.dumps({"texts": n}))
    return 0


def cmd_defend_transfer(args: argparse.Namespace) -> int:
    from . import _defense_transfer

    s = _defense_transfer.build(data_dir(), Path(args.out), args.n_boot)
    if args.json:
        print(json.dumps({"G1": s["G1"], "reading": s["reading"]}))
    return 0


def cmd_defend_v2_prepare(args: argparse.Namespace) -> int:
    from . import _defender_v2

    n = _defender_v2.prepare(data_dir())
    if args.json:
        print(json.dumps(n))
    return 0


def cmd_defend_v2_report(args: argparse.Namespace) -> int:
    from . import _defender_v2

    s = _defender_v2.build(data_dir(), Path(args.out), args.n_boot)
    if args.json:
        print(json.dumps({"H1": s["H1"]}))
    return 0


def cmd_defend_v2_loop_jobs(args: argparse.Namespace) -> int:
    from . import _defender_v2

    n = _defender_v2.loop_jobs(data_dir())
    if args.json:
        print(json.dumps(n))
    return 0


def cmd_defend_v2_loop_report(args: argparse.Namespace) -> int:
    from . import _defender_v2

    s = _defender_v2.build_loop(data_dir(), Path(args.out), args.n_boot)
    if args.json:
        print(json.dumps({"H2": s["H2"], "reading": s["reading"]}))
    return 0


def cmd_defend_compare_prepare(args: argparse.Namespace) -> int:
    from . import _model_compare

    n = _model_compare.prepare(data_dir())
    if args.json:
        print(json.dumps({"texts_to_score": n}))
    return 0


def cmd_defend_compare_report(args: argparse.Namespace) -> int:
    from . import _model_compare

    s = _model_compare.build(data_dir(), Path(args.out), args.n_boot)
    if args.json:
        print(json.dumps({"check": s["check"]}))
    return 0


def _bestofn_selectors() -> list[str]:
    from . import _bestofn

    return list(_bestofn.SELECTORS)


def cmd_attacks(args: argparse.Namespace) -> int:
    from . import _summary

    rs = _summary.build(Path(args.results), data_dir())
    if args.json:
        print(json.dumps([{k: r[k] for k in ("file", "arm", "rewritten", "n_ai")} | {
            "desklib_auroc": r["detectors"]["desklib"]["auroc"], "desklib_tpr": r["detectors"]["desklib"]["tpr"]}
            for r in rs]))
    return 0


def cmd_querycost(args: argparse.Namespace) -> int:
    from . import _querycost

    s = _querycost.build(data_dir(), Path(args.out))
    if args.json:
        print(json.dumps({k: {x: v[x] for x in ("evaded", "median_evaded", "queries_per_evasion")} for k, v in s.items()}))
    return 0


def cmd_raid_prepare(args: argparse.Namespace) -> int:
    from . import _raid

    n = _raid.prepare(data_dir())
    if args.json:
        print(json.dumps(n))
    return 0


def cmd_raid_select(args: argparse.Namespace) -> int:
    from . import _raid

    s = _raid.select(data_dir(), args.n_boot)
    if args.json:
        print(json.dumps({"generator": s["generator"], **{m: {k: s["detectors"][m]["desklib"][k] for k in ("tpr", "auroc")}
                                                          for m in s["detectors"]}}, default=float))
    return 0


def cmd_raid_generate(args: argparse.Namespace) -> int:
    from . import _raid

    if args.model == "deepseek-v4.1-flash":
        _raid.generate_deepseek(data_dir(), args.workers)
    else:  # Qwen3.8-27B runs on gpu1: write the items for gpu_finetune.py generate
        write_jsonl(data_dir() / "raid" / "qwen-items.jsonl", _raid.qwen_items(data_dir()))
    return 0


def cmd_raid_ingest(args: argparse.Namespace) -> int:
    from . import _raid

    n = _raid.ingest_recent(data_dir())
    if args.json:
        print(json.dumps(n))
    return 0


def cmd_raid_judge_check(args: argparse.Namespace) -> int:
    from . import _raid

    res = _raid.judge_check(data_dir(), _run_pool, args.workers)
    ok = res["task"]["pass"] and res["meaning"]["pass"]
    if args.json or not ok:
        print(json.dumps(res))
    return 0 if ok else 1


def _show(d: dict, as_json: bool) -> None:
    print(json.dumps(d) if as_json else "\n".join(f"{k}: {v}" for k, v in d.items()))


def cmd_email_extract(args: argparse.Namespace) -> int:
    from . import _email

    p = data_dir() / "emails" / "human.jsonl"
    if args.check:
        errs = _email.check(read_jsonl(p))
        print("\n".join(errs), end="\n" if errs else "", file=sys.stderr)
        return int(bool(errs))
    _show(_email.extract(p), args.json)
    return 0


def cmd_email_generate(args: argparse.Namespace) -> int:
    from . import _email_ai

    r = _email_ai.generate(data_dir() / "emails" / "ai.jsonl", args.pilot)
    _show(r, args.json)
    return int(r["missing"] > 0)


def cmd_email_shortcuts(args: argparse.Namespace) -> int:
    from . import _email_eval

    r = _email_eval.shortcuts(data_dir() / "emails")
    _show(r, args.json)
    return int(not r["ok"])


def cmd_email_prepare(args: argparse.Namespace) -> int:
    from . import _email_eval

    _show(_email_eval.prepare(data_dir()), args.json)
    return 0


def cmd_email_report(args: argparse.Namespace) -> int:
    from . import _email_eval

    s = _email_eval.build(data_dir(), args.n_boot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "email-finetune.json").write_text(json.dumps(s, indent=1) + "\n")
    (out / "email-finetune.md").write_text(_email_eval.markdown(s))
    if args.json:
        print(json.dumps(s))
    else:
        print(_email_eval.markdown(s))
    return 0


def cmd_email_inbox_prepare(args: argparse.Namespace) -> int:
    from . import _email_inbox

    _show(_email_inbox.prepare(data_dir() / "emails" / "inbox", args.since, args.until), args.json)
    return 0


def cmd_email_inbox_report(args: argparse.Namespace) -> int:
    from . import _email_inbox

    print(json.dumps(_email_inbox.report(data_dir() / "emails", args.seed)))
    return 0


def cmd_email_unread_top(args: argparse.Namespace) -> int:
    from . import _email_inbox

    rows = _email_inbox.unread_top(data_dir() / "emails", args.gpu_host, args.seed, args.n, args.query)
    if args.json:
        print(json.dumps(rows))
    else:
        for r in rows:
            print(f"{r['score']:.4f}{'*' if r['flagged'] else ' '} {r['date']} {r['kind']:5} {r['subject']}")
    return 0


def cmd_email_leak(args: argparse.Namespace) -> int:
    from . import _email_eval

    found = _email_eval.leaks(data_dir() / "emails", Path.cwd(), args.revs)
    print("\n".join(found), end="\n" if found else "", file=sys.stderr)
    return int(bool(found))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="detbench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download raw human sources into data/raw").set_defaults(fn=cmd_fetch)
    c = sub.add_parser("corpus", help="build data/human.jsonl (or --check it)")
    c.add_argument("--check", action="store_true", help="only validate the existing file")
    c.add_argument("--json", action="store_true", help="print per-domain counts and median length")
    c.set_defaults(fn=cmd_corpus)
    b = sub.add_parser("briefs", help="one-sentence content brief per human doc -> data/briefs.jsonl")
    b.add_argument("--limit", type=int, default=None)
    b.add_argument("--workers", type=int, default=6)
    b.set_defaults(fn=cmd_briefs)
    g = sub.add_parser("generate", help="AI counterparts from API generators -> data/ai.jsonl (resumable)")
    g.add_argument("--models", help=f"comma list, default all of {','.join(_generate.API_GENERATORS)}")
    g.add_argument("--limit", type=int, default=None)
    g.add_argument("--workers", type=int, default=6)
    g.add_argument("--prompts", action="store_true",
                   help="print pending jobs as JSONL instead of running (also for GPU_GENERATORS, run by gpu_generate.py)")
    g.set_defaults(fn=cmd_generate)
    u = sub.add_parser("units", help="texts x length buckets -> data/units.jsonl + data/texts.jsonl")
    u.add_argument("--json", action="store_true", help="print counts")
    u.set_defaults(fn=cmd_units)
    j = sub.add_parser("judge", help="LLM-as-judge scores -> data/scores-judge.jsonl (resumable)")
    j.add_argument("--lengths", default="300", help="comma list of unit lengths to judge (default 300)")
    j.add_argument("--limit", type=int, default=None)
    j.add_argument("--workers", type=int, default=8)
    j.set_defaults(fn=cmd_judge)
    s = sub.add_parser("score", help="check score completeness (--check); GPU scores come from gpu_score.py")
    s.add_argument("--check", action="store_true", required=True)
    s.add_argument("--judge-lengths", default="300")
    s.set_defaults(fn=cmd_score)
    r = sub.add_parser("report", help="results/report.md + results/summary.json (pre-registered analysis)")
    r.add_argument("--out", default="results")
    r.add_argument("--n-boot", type=int, default=10_000)
    r.add_argument("--json", action="store_true", help="print recommended set and hypothesis verdicts")
    r.set_defaults(fn=cmd_report)
    e = sub.add_parser("evade", help="black-box evasion experiment (prereg/2026-11-28-prompt-evasion.md)")
    es = e.add_subparsers(dest="evade_cmd", required=True)
    x = es.add_parser("jobs", help="starting texts + target -> data/evade/jobs.jsonl, for gpu_evade.py")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_evade_jobs)
    x = es.add_parser("judge-check", help="instrument check of the validity judge; silent when it passes")
    x.add_argument("--exp", default="evade", help="experiment whose texts it will judge (default evade; the first "
                   "three experiments share one check)")
    x.add_argument("--workers", type=int, default=6)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_evade_judge_check)
    x = es.add_parser("finals", help="final text per unit (validity judge) from data/EXP/loop/")
    x.add_argument("--exp", default="evade", help="experiment directory under data/ (default evade)")
    x.add_argument("--workers", type=int, default=6)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_evade_finals)
    x = es.add_parser("meaning", help="exploratory: do the loops' final texts keep the content? meaning judge -> "
                      "results/loop-meaning.md + .json")
    x.add_argument("--workers", type=int, default=8)
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_evade_meaning)
    x = es.add_parser("round1-texts", help="data/EXP/texts-round1.jsonl: the round-1 rewrites, for gpu_score.py")
    x.add_argument("--exp", default="evade-terra", help="experiment directory under data/ (default evade-terra)")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_evade_round1_texts)
    x = es.add_parser("report", help="results/evasion[-terra|-deepseek|-sonnet|-kimi].md + .json")
    x.add_argument("--exp", default="evade", help="experiment directory under data/ (default evade)")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_evade_report)
    x = es.add_parser("api-loop", help="evasion loop with an API attacker; desklib scoring on gpu1 (amendment 2)")
    x.add_argument("--exp", default="evade-terra")
    x.add_argument("--attacker", default="gpt-5.6-terra")
    x.add_argument("--rounds", type=int, default=10)
    x.add_argument("--workers", type=int, default=8)
    x.add_argument("--defended-model", help="attack this fine-tuned desklib (directory on gpu1, relative to the home) "
                   "instead of the released one; needs data/EXP/jobs.jsonl (detbench defend v2-loop-jobs)")
    x.set_defaults(fn=cmd_evade_api_loop)
    im = sub.add_parser("imitate", help="a model imitates human writing from its measured tells "
                        "(prereg/2026-11-30-imitate-human.md)").add_subparsers(dest="imitate_cmd", required=True)
    x = im.add_parser("rules", help="derive the model's rules on the derive half -> data/EXP/rules.json; prints them")
    x.add_argument("--exp", default="imitate-deepseek")
    x.set_defaults(fn=cmd_imitate_rules)
    x = im.add_parser("run", help="one rewrite per starting text and arm -> data/EXP/ARM/rewrites.jsonl")
    x.add_argument("--exp", default="imitate-deepseek")
    x.add_argument("--arms", default="rules,control")
    x.add_argument("--workers", type=int, default=8)
    x.set_defaults(fn=cmd_imitate_run)
    x = im.add_parser("finals", help="validity judge; final text per unit and arm -> finals.jsonl, texts-final.jsonl")
    x.add_argument("--exp", default="imitate-deepseek")
    x.add_argument("--workers", type=int, default=6)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_imitate_finals)
    x = im.add_parser("report", help="results/EXP.md + .json (after gpu_score.py on texts-final.jsonl)")
    x.add_argument("--exp", default="imitate-deepseek")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_imitate_report)
    bn = sub.add_parser("bestofn", help="sentence-level best-of-N against a detector (prereg/2026-11-30-bestofn.md, "
                        "prereg/2026-12-01-bestofn-selectors.md)"
                        ).add_subparsers(dest="bestofn_cmd", required=True)
    x = bn.add_parser("judge-check", help="instrument check of the meaning judge; silent when it passes")
    x.add_argument("--exp", default="bestofn-deepseek")
    x.add_argument("--workers", type=int, default=6)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_bestofn_judge_check)
    x = bn.add_parser("run", help="the search; selector scoring on gpu1 -> data/EXP/{cands,accepted,scores}.jsonl")
    x.add_argument("--exp", default="bestofn-deepseek")
    x.add_argument("--selector", choices=sorted(_bestofn_selectors()),
                   help="detector that scores the candidates (default desklib; stored in data/EXP/config.json)")
    x.add_argument("--rewriter", help="rewriter model (default azure/deepseek-flash; gpu1:MODEL = vLLM batch on gpu1)")
    x.add_argument("--dataset", choices=("benchmark", "raid", "defended"),
                   help="starting texts (default benchmark; defended: eval-half benchmark, `detbench defend`)")
    x.add_argument("--workers", type=int, default=12)
    x.set_defaults(fn=cmd_bestofn_run)
    x = bn.add_parser("finals", help="task + meaning judges; final text per unit -> finals.jsonl, texts-final.jsonl")
    x.add_argument("--exp", default="bestofn-deepseek")
    x.add_argument("--workers", type=int, default=6)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_bestofn_finals)
    x = bn.add_parser("report", help="results/EXP.md + .json (after gpu_score.py on texts-final.jsonl)")
    x.add_argument("--exp", default="bestofn-deepseek")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_bestofn_report)
    ln = sub.add_parser("learned", help="learn a prompt on the derive half, test it held-out "
                        "(prereg/2026-11-30-learned-prompt.md)").add_subparsers(dest="learned_cmd", required=True)
    x = ln.add_parser("optimize", help="optimize the instruction with desklib's scores -> data/learned-deepseek/")
    x.add_argument("--domain", help="optimize for one domain (amendment 1) -> optimized-DOMAIN.json")
    x.add_argument("--workers", type=int, default=12)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_learned_optimize)
    x = ln.add_parser("fewshot", help="few-shot examples from the best-of-N finals -> fewshot.json")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_learned_fewshot)
    x = ln.add_parser("run", help="one rewrite per eval-half text and arm")
    x.add_argument("--arms", default="optimized,optimized_domain,fewshot")
    x.add_argument("--workers", type=int, default=12)
    x.set_defaults(fn=cmd_learned_run)
    x = ln.add_parser("finals", help="character check + task + meaning judges -> finals.jsonl, texts-final.jsonl")
    x.add_argument("--workers", type=int, default=6)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_learned_finals)
    x = ln.add_parser("report", help="results/learned-deepseek.md + .json (after gpu_score.py)")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_learned_report)
    ft = sub.add_parser("finetune", help="a rewriter fine-tuned on best-of-N pairs, tested held-out "
                        "(prereg/2026-12-01-finetune-rewriter.md)").add_subparsers(dest="finetune_cmd", required=True)
    x = ft.add_parser("prepare", help="pairs, check and eval items for gpu_finetune.py -> data/finetune-qwen38/")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_finetune_prepare)
    x = ft.add_parser("check", help="C1: the adapter is applied (after gpu_finetune.py rename + generate)")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_finetune_check)
    x = ft.add_parser("ingest", help="eval-out.jsonl -> <arm>/rewrites.jsonl")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_finetune_ingest)
    x = ft.add_parser("finals", help="character check + task + meaning judges -> finals.jsonl, texts-final.jsonl")
    x.add_argument("--workers", type=int, default=6)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_finetune_finals)
    x = ft.add_parser("report", help="results/finetune-qwen38.md + .json (after gpu_score.py)")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_finetune_report)
    df = sub.add_parser("defend", help="recalibrate or fine-tune desklib on best-of-N texts "
                        "(prereg/2026-12-02-defender.md)").add_subparsers(dest="defend_cmd", required=True)
    x = df.add_parser("prepare", help="derive/eval split -> data/defender/{train,eval,texts}.jsonl, data/defended/")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_defend_prepare)
    x = df.add_parser("report", help="D1, D2 -> results/defender.md + .json; data/defended/scores-gpu.jsonl for b2 "
                      "(after gpu_score.py --groups desklib,desklib-defended on defender/texts.jsonl)")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_defend_report)
    x = df.add_parser("transfer-texts", help="eval-half texts of the feedback loops -> data/defense-transfer/texts.jsonl")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_defend_transfer_texts)
    x = df.add_parser("transfer", help="G1 -> results/defense-transfer.md + .json (after gpu_score.py --groups "
                      "desklib,desklib-defended on defense-transfer/texts.jsonl)")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_defend_transfer)
    x = df.add_parser("v2-prepare", help="v1's training set + sonnet's derive-half loop texts -> "
                      "data/defender-v2/{train,texts}.jsonl (prereg/2026-12-30-defender-v2.md)")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_defend_v2_prepare)
    x = df.add_parser("v2-report", help="H1 -> results/defender-v2.md + .json (after gpu_defend.py and gpu_score.py with "
                      "DEFENDED_MODEL)")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_defend_v2_report)
    x = df.add_parser("v2-loop-jobs", help="arm c2: starting texts, target and round 0 of sonnet's loop against v2 -> "
                      "data/evade-sonnet-v2/ (only if H1 is supported)")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_defend_v2_loop_jobs)
    x = df.add_parser("v2-loop-report", help="H2 -> results/evasion-sonnet-v2.md + .json (after gpu_score.py with "
                      "DEFENDED_MODEL on evade-sonnet-v2/texts-final.jsonl)")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_defend_v2_loop_report)
    x = df.add_parser("compare-prepare", help="v2 against the email model: texts to score -> data/v2-vs-email/texts.jsonl")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_defend_compare_prepare)
    x = df.add_parser("compare-report", help="v2 against the email model -> results/v2-vs-email.md + .json (after "
                      "gpu_email_score.py on the emails' GPU host)")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_defend_compare_report)
    x = sub.add_parser("attacks", help="one table of every evasion attempt -> results/attacks.md (from results/*.json)")
    x.add_argument("--results", default="results")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_attacks)
    x = sub.add_parser("querycost", help="detector queries per text needed to evade -> results/query-cost.md")
    x.add_argument("--out", default="results")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_querycost)
    rd = sub.add_parser("raid", help="RAID as a second dataset (prereg/2026-12-01-external-validity.md)"
                        ).add_subparsers(dest="raid_cmd", required=True)
    x = rd.add_parser("prepare", help="120 documents per domain -> data/raid/{humans,candidates,texts}.jsonl")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_raid_prepare)
    x = rd.add_parser("select", help="the generator desklib catches best -> data/raid/jobs.jsonl (after gpu_score.py)")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_raid_select)
    x = rd.add_parser("generate", help="recent-model starting texts (amendment 1): deepseek-v4.1-flash via Azure, "
                      "or the Qwen3.8-27B items for gpu1 -> data/raid/qwen-items.jsonl")
    x.add_argument("--model", choices=("deepseek-v4.1-flash", "Qwen3.8-27B"), required=True)
    x.add_argument("--workers", type=int, default=16)
    x.set_defaults(fn=cmd_raid_generate)
    x = rd.add_parser("ingest", help="generations -> data/raid/recent.jsonl, texts-recent.jsonl")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_raid_ingest)
    x = rd.add_parser("judge-check", help="task and meaning judges' instrument checks on the RAID jobs")
    x.add_argument("--workers", type=int, default=6)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_raid_judge_check)
    em = sub.add_parser("email", help="fine-tune desklib on emails (prereg/2026-12-22-email-finetune.md); private "
                        "mails stay under data/emails/").add_subparsers(dest="email_cmd", required=True)
    x = em.add_parser("extract", help="human mails from notmuch -> data/emails/human.jsonl; prints counts only")
    x.add_argument("--check", action="store_true", help="validate it; silent and exit 0 when valid")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_email_extract)
    x = em.add_parser("inbox-prepare", help="mails received in a period, and in 2022 as a reference -> "
                      "data/emails/inbox/; prints counts only")
    x.add_argument("--since", required=True, help="YYYY-MM-DD")
    x.add_argument("--until", required=True, help="YYYY-MM-DD")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_email_inbox_prepare)
    x = em.add_parser("inbox-report", help="share flagged by the fine-tuned model, from inbox/scores-SEED.jsonl "
                      "(tools/gpu_email_score.py); JSON, aggregates only")
    x.add_argument("--seed", type=int, default=20261222)
    x.set_defaults(fn=cmd_email_inbox_report)
    x = em.add_parser("unread-top", help="the unread mails from people that look most LLM-written (* = over the "
                      "threshold); shows private subjects, for the operator's screen only")
    x.add_argument("-n", type=int, default=10)
    x.add_argument("--gpu-host", default=os.environ.get("DETBENCH_GPU_HOST"), required="DETBENCH_GPU_HOST" not in os.environ,
                   help="SSH name of the host with the trained model (default: $DETBENCH_GPU_HOST)")
    x.add_argument("--query", default="tag:kth-inbox and tag:unread", help="notmuch query (default: %(default)s)")
    x.add_argument("--seed", type=int, default=20261222)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_email_unread_top)
    x = em.add_parser("generate", help="emails from invented briefs -> data/emails/ai.jsonl (resumable)")
    x.add_argument("--pilot", type=int, help="only the first N jobs per generator and arm")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_email_generate)
    x = em.add_parser("shortcuts", help="format-only and topic-only classifiers; exit 1 above the allowed AUROC")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_email_shortcuts)
    x = em.add_parser("prepare", help="data/emails/{train,texts,index}.jsonl for gpu_defend.py and gpu_score.py")
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_email_prepare)
    x = em.add_parser("report", help="results/email-finetune.md + .json, aggregates only (after gpu_score.py)")
    x.add_argument("--out", default="results")
    x.add_argument("--n-boot", type=int, default=10_000)
    x.add_argument("--json", action="store_true")
    x.set_defaults(fn=cmd_email_report)
    x = em.add_parser("leak-check", help="does a git range repeat a private mail? silent and exit 0 when it does not")
    x.add_argument("revs", help="e.g. main..HEAD")
    x.set_defaults(fn=cmd_email_leak)
    args = p.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
