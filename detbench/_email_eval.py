"""Emails: shortcut checks, scoring jobs, report and leak check (prereg/2026-12-22-email-finetune.md).

Prints and returns aggregates only; per-mail values stay under data/emails/.
"""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

from . import _email, _email_ai
from ._metrics import auroc, threshold, tpr_at_fpr
from ._text import sha

SEEDS = (20261222, 20261223, 20261224)  # the first gives the verdict
CHECK_MAX = 0.65
# A0: released desklib's thresholds at 1% FPR in the benchmark, by length bucket (50, 150, 300 words)
A0_THRESHOLDS = ((100, 0.9988821148872375), (225, 0.9818040132522583), (10**9, 0.9433653950691223))
BUCKETS = ((50, 100), (100, 225), (225, 10**9))


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def ai_emails(d: Path) -> list[dict]:
    """The generated emails, normalised by the current rules, without those that became too short."""
    rows = [{**r, "text": _email.normalize(r["raw"])} for r in read(d / "ai.jsonl")]
    return [{**r, "words": _email.words(r["text"])} for r in rows if _email.words(r["text"]) >= _email.MIN_WORDS]


# --- shortcut checks -------------------------------------------------------------------------------------------------

# word starts, chosen by hand before looking at any difference between the two sides
TOPIC_STEMS = tuple("""software program code develop test bug repair fault debug compiler java python javascript android
mobile web cloud security vulnerab attack crypto blockchain smart machine deep neural learning data dataset mining graph
model formal verif static analysis dynamic open source github repositor patch devops deploy continuous docker microservice
api framework library tool energy hardware embedded robot automotive vehicle health medical biolog physics math statistic
econom business startup company industry customer market product phd postdoc master bachelor student thesis internship
degree university department faculty professor supervis research project paper article journal conference workshop seminar
talk lecture course exam grade teach committee review submission deadline proposal grant fund application position job cv
scholarship visa interview recruit letter defense opponent evaluat meeting zoom skype schedule agenda room calendar
registration travel hotel flight invoice payment contract form account password system server install update invit
collaborat partner visit network community group team event dinner lunch newslet survey book chapter editor publish award
stockholm sweden kth france europe china india germany""".split())


def topic_features(t: str) -> list[float]:
    """Presence of each topic stem: what the mail is about, not how it is written."""
    starts = set(re.findall(r"[a-z]+", t.lower()))
    joined = " " + " ".join(sorted(starts))
    return [float(f" {s}" in joined) for s in TOPIC_STEMS]


def format_features(t: str) -> list[float]:
    """Marks of layout and typing that survive normalisation, per 100 words, and length; no words, and not the
    comma, full stop, question or exclamation mark (style, which the detector may use)."""
    n = max(len(t.split()), 1)
    per = lambda pattern: 100 * len(re.findall(pattern, t)) / n
    return [per(r"LINK"), per(r"\d+"), per(r'"'), per(r"[()]"), per(r":"), per(r";"), per(r"/"), per(r"[\[\]{}<>|\\#*_=~^@&%$+]"),
            per(r"\b[A-Z]{2,}\b"), per(r"\w-\w"), per(r"\.\.\."), per(r"[a-z][.,][a-zA-Z]"), float(np.log(n)),
            float(t[:1].islower()), float(t[-1:] in ".!?")]


def _logistic():  # type: ignore[no-untyped-def]
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, max_iter=2000, class_weight="balanced"))


def topic_balanced(rows: list[tuple[str, int]], bins: int = 10) -> list[tuple[str, int]]:
    """Amendment 3: drop texts until, in each tenth of a topic-only score (5-fold, on these rows), human and AI
    have the proportions they have overall, so that topic does not tell them apart."""
    from sklearn.model_selection import cross_val_predict

    x, y = np.array([topic_features(t) for t, _ in rows]), np.array([v for _, v in rows])
    rng = np.random.default_rng(_email.SEED)
    order = rng.permutation(len(rows))
    p = np.empty(len(rows))
    p[order] = cross_val_predict(_logistic(), x[order], y[order], cv=5, method="decision_function")
    cell = np.searchsorted(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]), p)
    n = np.bincount(y, minlength=2)
    keep: list[int] = []
    for b in range(bins):
        i = [np.flatnonzero((cell == b) & (y == v)) for v in (0, 1)]
        share = min(len(i[v]) / n[v] for v in (0, 1))
        for v in (0, 1):
            keep += rng.permutation(i[v])[: round(share * n[v])].tolist()
    return [rows[i] for i in sorted(keep)]


def training_rows(hum: list[dict], ai: list[dict]) -> list[tuple[str, int]]:
    return topic_balanced([(r["text"], 0) for r in hum if r["split"] == "train"]
                          + [(r["text"], 1) for r in ai if r["arm"] == "train"])


def shortcut_auroc(train: list[tuple[str, int]], test: list[tuple[str, int]],
                   features: Callable[[str], list[float]]) -> float:
    """Held-out AUROC of a regularised logistic regression on `features`."""
    x, y = np.array([features(t) for t, _ in train]), np.array([v for _, v in train])
    xt, yt = np.array([features(t) for t, _ in test]), np.array([v for _, v in test])
    p = _logistic().fit(x, y).decision_function(xt)
    return auroc(p[yt == 0], p[yt == 1])


def shortcuts(d: Path) -> dict:
    hum, ai = read(d / "human.jsonl"), ai_emails(d)
    train = training_rows(hum, ai)
    test = [(r["text"], 0) for r in hum if r["split"] == "test"] + [(r["text"], 1) for r in ai if r["arm"] == "test"]
    a: dict[str, float] = {"format": shortcut_auroc(train, test, format_features), "topic": shortcut_auroc(train, test, topic_features)}
    ok = a["format"] <= CHECK_MAX and a["topic"] <= CHECK_MAX
    return {**a, "max": CHECK_MAX, "ok": ok, "train": [sum(v == k for _, v in train) for k in (0, 1)]}


# --- scoring jobs ----------------------------------------------------------------------------------------------------

def prepare(data: Path, n_bench_ai: int = 500) -> dict:
    """data/emails/{train,texts,index}.jsonl: the trainer's rows, the texts to score, and what each text is."""
    d = data / "emails"
    hum, ai = read(d / "human.jsonl"), ai_emails(d)
    idx = [{"set": f"human-{r['split']}", "label": 0, "cluster": r["key"], "words": r["words"], "text": r["text"]}
           for r in hum]
    idx += [{"set": f"ai-{r['arm']}", "label": 1, "cluster": r["brief"], "words": r["words"], "text": r["text"],
             "model": r["model"], "genre": r["genre"], "human": r["human"]} for r in ai]
    # the same texts as received (quoted history cut), to see what normalising costs the released desklib
    idx += [{"set": f"raw-human-{r['split']}", "label": 0, "cluster": r["key"], "text": _email.unquoted(r["raw"])}
            for r in hum if r["split"] != "train"]
    idx += [{"set": "raw-ai-test", "label": 1, "cluster": r["brief"], "model": r["model"], "text": r["raw"].strip()}
            for r in ai if r["arm"] == "test"]
    pilot = [r for r in read(d / "pilot" / "ai.jsonl")]
    idx += [{"set": "pilot-ai", "label": 1, "cluster": r["k"], "model": r["k"].split(":")[1],
             "text": _email.normalize(r["text"])} for r in pilot]
    idx += [{"set": "recent-applications", "label": -1, "cluster": str(i), "text": _email.normalize(r["text"])}
            for i, r in enumerate(read(d / "pilot" / "recent.jsonl"))]
    text = {r["sha"]: r["text"] for r in read(data / "texts.jsonl")}
    units = [u for u in read(data / "units.jsonl") if u["length"] == "300" and u["domain"] in
             ("iclr", "essay_native", "essay_nonnative", "wikipedia")]
    bench_ai = [u for u in units if u["label"] == 1]
    pick = np.random.default_rng(_email.SEED).permutation(len(bench_ai))[:n_bench_ai]
    idx += [{"set": "bench", "label": u["label"], "cluster": u["doc"], "text": text[u["sha"]]}
            for u in [u for u in units if u["label"] == 0] + [bench_ai[i] for i in sorted(pick)]]
    for r in idx:
        r["sha"], r["words"] = sha(r["text"]), len(r["text"].split())
    idx = [r for r in idx if r["words"] >= _email.MIN_WORDS]
    train = training_rows(hum, ai)
    used = {t for t, _ in train}
    for r in idx:
        if r["set"] in ("human-train", "ai-train") and r["text"] not in used:
            r["set"] += "-dropped"
    _email.write_private(d / "train.jsonl", [{"text": t, "label": v} for t, v in train])
    _email.write_private(d / "texts.jsonl", [{"sha": s, "text": t} for s, t in
                                             sorted({r["sha"]: r["text"] for r in idx if not r["set"].endswith("-dropped")}.items())])
    _email.write_private(d / "index.jsonl", [{k: v for k, v in r.items() if k != "text"} for r in idx])
    return dict(Counter(r["set"] for r in idx))


# --- report ----------------------------------------------------------------------------------------------------------

def _boot(rows: list[dict], flag: np.ndarray, n: int, seed: int = 20261128) -> tuple[float, float]:
    """95% CI of the flagged share, resampling clusters (brief or sender)."""
    names = {c: i for i, c in enumerate(sorted({r["cluster"] for r in rows}))}
    c = np.array([names[r["cluster"]] for r in rows])
    hit, size = np.bincount(c, flag, len(names)), np.bincount(c, minlength=len(names))
    w = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=n)
    lo, hi = np.percentile((w @ hit) / (w @ size), [2.5, 97.5])
    return float(lo), float(hi)


def scores(d: Path) -> dict[tuple[str, str], float]:
    """(sha, detector) -> score, from tools/gpu_email.sh's files: 'desklib' (released) and 'email-SEED'."""
    out = {(r["sha"], "desklib"): r["score"] for r in read(d / "scores-released.jsonl")}
    for s in SEEDS:
        out |= {(r["sha"], f"email-{s}"): r["score"] for r in read(d / f"scores-{s}.jsonl")}
    return out


def _a0_flag(rows: list[dict], s: np.ndarray) -> np.ndarray:
    return s > np.array([next(t for hi, t in A0_THRESHOLDS if r["words"] < hi) for r in rows])


def _has(key: str, value: object, r: dict, unseen: bool = False) -> bool:
    return r[key] == value and (not unseen or r["model"] in _email_ai.TEST_ONLY)


def _unseen(r: dict) -> bool:
    return r["model"] in _email_ai.TEST_ONLY


def _within(lo: int, hi: int, r: dict, unseen: bool = False) -> bool:
    return lo <= r["words"] < hi and (not unseen or r["model"] in _email_ai.TEST_ONLY)


def build(data: Path, n_boot: int = 10_000) -> dict:
    """Every number of the report, aggregates only."""
    d = data / "emails"
    idx = read(d / "index.jsonl")
    sc = scores(d)

    def pick(name: str, det: str, f: Callable[[dict], bool] = lambda r: True) -> tuple[list[dict], np.ndarray]:
        rows = [r for r in idx if r["set"] == name and f(r)]
        return rows, np.array([sc[(r["sha"], det)] for r in rows])

    def arm(det: str, a0: bool = False) -> dict:
        val, test_h = pick("human-val", det)[1], pick("human-test", det)
        t = {q: threshold(val, q) for q in (0.01, 0.05)}

        def fl(rows: list[dict], s: np.ndarray) -> np.ndarray:
            return _a0_flag(rows, s) if a0 else s > t[0.01]

        def share(rows: list[dict], s: np.ndarray) -> dict:
            if not rows:
                return {"n": 0}
            f = fl(rows, s).astype(float)
            out: dict = {"n": len(rows), "flagged": float(f.mean()), "ci": _boot(rows, f, n_boot),
                   "auroc": auroc(test_h[1], s)}
            if not a0:
                out["flagged_at_5"] = float((s > t[0.05]).mean())
            return out

        def unseen(r: dict) -> bool:
            return r["model"] in _email_ai.TEST_ONLY

        def by(name: str, f: Callable[[dict], bool]) -> dict:
            return share(*pick(name, det, f))

        res = {
            "threshold": None if a0 else t[0.01],
            "fpr_2022": {k: v for k, v in share(*test_h).items() if k != "auroc"},
            "test_only": share(*pick("ai-test", det, unseen)),
            "seen": share(*pick("ai-test", det, lambda r: not unseen(r))),
            "polish": share(*pick("ai-polish", det)),
            "pilot": share(*pick("pilot-ai", det)),
            "recent_flagged": int(fl(*pick("recent-applications", det)).sum()),
            "recent_n": len(pick("recent-applications", det)[0]),
            "by_model": {m: by("ai-test", partial(_has, "model", m))
                         for m in _email_ai.TRAIN_GENERATORS + _email_ai.TEST_ONLY},
            "by_genre": {g: by("ai-test", partial(_has, "genre", g, unseen=True))
                         for g in _email_ai.SCENARIOS},
            "by_words": {f"{lo}-{hi - 1}" if hi < 10**9 else f"{lo}+":
                         {"ai": by("ai-test", partial(_within, lo, hi, unseen=True)),
                          "human": by("human-test", partial(_within, lo, hi))}
                         for lo, hi in BUCKETS},
            "by_style": {n: by("ai-test", partial(_has, "human", v, unseen=True))
                         for n, v in (("plain", False), ("human-like", True))},
        }
        br, bs = pick("bench", det)
        lab, doc = np.array([r["label"] for r in br]), np.array([r["cluster"] for r in br])
        res["bench"] = {**tpr_at_fpr(bs[lab == 0], doc[lab == 0], bs[lab == 1], doc[lab == 1]),
                        "auroc": auroc(bs[lab == 0], bs[lab == 1]), "n_human": int((lab == 0).sum()),
                        "n_ai": int((lab == 1).sum())}
        tr = [pick(x, det)[1] for x in ("human-train", "ai-train")]
        res["train_auroc"] = auroc(*tr)
        return res

    arms = {"A0": arm("desklib", a0=True), "A1": arm("desklib"), "A2": arm(f"email-{SEEDS[0]}")}
    spread = {str(s): arm(f"email-{s}") for s in SEEDS[1:]}
    # seen minus unseen generators of A2, paired by brief
    rows, s = pick("ai-test", f"email-{SEEDS[0]}")
    f = (s > arms["A2"]["threshold"]).astype(float)
    un = np.array([r["model"] in _email_ai.TEST_ONLY for r in rows])
    briefs = {b: i for i, b in enumerate(sorted({r["cluster"] for r in rows}))}
    c = np.array([briefs[r["cluster"]] for r in rows])
    k = len(briefs)
    w = np.random.default_rng(20261128).multinomial(k, np.full(k, 1 / k), size=n_boot)
    parts = [(w @ np.bincount(c[m], f[m], k)) / (w @ np.bincount(c[m], minlength=k)) for m in (~un, un)]
    gap: dict = {"gap": float(f[~un].mean() - f[un].mean()),
           "ci": [float(x) for x in np.percentile(parts[0] - parts[1], [2.5, 97.5])]}
    rh, ra = pick("raw-human-test", "desklib"), pick("raw-ai-test", "desklib", _unseen)
    raw: dict = {"n": len(ra[0])}
    if raw["n"]:
        t = threshold(pick("raw-human-val", "desklib")[1])
        raw |= {"fpr_2022": float((rh[1] > t).mean()), "test_only": float((ra[1] > t).mean()), "auroc": auroc(rh[1], ra[1])}
    return {"arms": arms, "raw_a1": raw, "spread": spread, "gap_seen_unseen": gap, "counts": dict(Counter(r["set"] for r in idx)),
            "shortcuts": shortcuts(d), "verdict": verdict(arms),
            "predictions": {"E1": arms["A1"]["test_only"]["flagged"] < 0.30,
                            "E2": arms["A2"]["test_only"]["flagged"] >= 0.80, "E3": gap["gap"] >= 0.10}}


def verdict(arms: dict[str, dict]) -> str:
    """The plan's [read] block."""
    a1, a2 = arms["A1"]["test_only"], arms["A2"]["test_only"]
    fpr = arms["A2"]["fpr_2022"]["flagged"]
    if a2["flagged"] < a1["flagged"] or fpr > 0.10:
        return "DISASTER"
    return "GO" if a2["flagged"] >= 0.80 and a2["ci"][0] >= 0.70 and fpr <= 0.03 else "STOP"


# --- leak check ------------------------------------------------------------------------------------------------------

def leaks(d: Path, repo: Path, revs: str) -> list[str]:
    """Places in the added lines and commit messages of `revs` that repeat a private mail (address, sender name,
    subject, Message-ID or 8 consecutive words); describes the place, never the mail."""
    mails = read(d / "human.jsonl") + read(d / "pilot" / "mails.jsonl") + read(d / "pilot" / "recent.jsonl")
    own = re.compile(r"monperrus|monp@|gnieh", re.I)
    addrs = {a for r in mails + read(d / "heads.jsonl") if (a := r.get("addr", "").lower()) and not own.search(a)}
    ids = {i for r in mails + read(d / "heads.jsonl") if len(i := r.get("id", "").strip("<> ")) > 8}
    names, subjects, grams = set(), set(), set()
    squash = lambda s: " ".join(re.findall(r"\w+", s.lower()))
    for r in mails:
        n = squash(re.sub(r"<.*", "", r.get("from") or r.get("frm") or ""))
        if len(n.split()) >= 2 and not own.search(n):
            names.add(n)
        s = squash(r.get("subject") or "")
        if len(s.split()) >= 4:
            subjects.add(s)
        grams |= _email.shingles(r.get("raw") or "") | _email.shingles(r["text"])
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout
    blocks: dict[str, list[str]] = {"commit messages": git("log", "--format=%B", revs).splitlines()}
    name = ""
    for ln in git("diff", "--unified=0", revs).splitlines():
        if ln.startswith("+++ "):
            name = ln[6:]
            blocks[name] = []
        elif ln.startswith("+"):
            blocks[name].append(ln[1:])
    out = []
    for where, lines in blocks.items():
        text = "\n".join(lines)
        flat, low = f" {squash(text)} ", text.lower()
        out += [f"{where}: address"] * any(a in low for a in addrs)
        out += [f"{where}: Message-ID"] * any(i in text for i in ids)
        out += [f"{where}: sender name"] * any(f" {n} " in flat for n in names)
        out += [f"{where}: subject"] * any(f" {s} " in flat for s in subjects)
        out += [f"{where}: 8-word sequence"] * bool(_email.shingles(text) & grams)
    return out


# --- markdown --------------------------------------------------------------------------------------------------------

def _pct(r: dict) -> str:
    return f"{100 * r['flagged']:.1f} [{100 * r['ci'][0]:.1f}, {100 * r['ci'][1]:.1f}]" if r["n"] else "-"


def markdown(s: dict) -> str:
    a = s["arms"]
    cols = list(a)
    row = lambda name, f: f"| {name} | " + " | ".join(f(a[c]) for c in cols) + " |"
    head = ["| | A0 released, benchmark threshold | A1 released, 2021 threshold | A2 fine-tuned, 2021 threshold |",
            "|---|---|---|---|"]
    n = s["counts"]
    out = ["# desklib fine-tuned on emails", "",
           "Pre-registered in `prereg/2026-12-22-email-finetune.md`. Percent of emails flagged, 95% bootstrap CI by "
           "brief (AI) or sender (human). The human mails are private: aggregates only.", "",
           f"Human mails: {n['human-train']} train (to 2020), {n['human-val']} validation (2021), {n['human-test']} test "
           f"(2022). AI emails: {n['ai-train']} train, {n['ai-test']} test, {n.get('ai-polish', 0)} polish. "
           f"The 1% threshold rests on {int(0.01 * n['human-val'])} of the {n['human-val']} validation mails.", "",
           f"Verdict of the [read] rule: **{s['verdict']}**. " + ", ".join(
               f"{k} {'supported' if v else 'refuted'}" for k, v in s["predictions"].items()) + ".", "", *head,
           row("false alarms, 2022 human mail", lambda x: _pct(x["fpr_2022"])),
           row("test-only generators", lambda x: _pct(x["test_only"])),
           row("training generators, new briefs", lambda x: _pct(x["seen"])),
           row("polished human-style drafts", lambda x: _pct(x["polish"])),
           row("40 pilot emails", lambda x: _pct(x["pilot"])),
           row("AUROC, test-only generators", lambda x: f"{x['test_only']['auroc']:.3f}"),
           row("AUROC, polish", lambda x: f"{x['polish']['auroc']:.3f}"),
           row("test-only, threshold at 5% FPR", lambda x: f"{100 * x['test_only']['flagged_at_5']:.1f}"
               if "flagged_at_5" in x["test_only"] else "-"),
           row("false alarms, threshold at 5% FPR", lambda x: f"{100 * x['fpr_2022']['flagged_at_5']:.1f}"
               if "flagged_at_5" in x["fpr_2022"] else "-"),
           row("recent applications flagged (author unknown)", lambda x: f"{x['recent_flagged']} of {x['recent_n']}"),
           row("benchmark texts (300 words): TPR at 1% FPR", lambda x: f"{100 * x['bench']['tpr']:.1f}"),
           row("benchmark texts: AUROC", lambda x: f"{x['bench']['auroc']:.3f}"), ""]
    for title, key in (("generator", "by_model"), ("genre (test-only generators)", "by_genre"),
                       ("instruction (test-only generators)", "by_style")):
        out += [f"## By {title}", "", *head]
        out += [row(f"{k} (n={a['A1'][key][k]['n']})", lambda x, k=k, key=key: _pct(x[key][k])) for k in a["A1"][key]] + [""]
    out += ["## By length in words (test-only generators; false alarms on 2022 mail)", "", *head]
    for k in a["A1"]["by_words"]:
        out += [row(f"{k}, AI (n={a['A1']['by_words'][k]['ai']['n']})", lambda x, k=k: _pct(x["by_words"][k]["ai"])),
                row(f"{k}, human (n={a['A1']['by_words'][k]['human']['n']})",
                    lambda x, k=k: _pct(x["by_words"][k]["human"]))]
    g = s["gap_seen_unseen"]
    out += ["", "## Checks", "",
            f"- A2, training minus test-only generators: {100 * g['gap']:.1f} points "
            f"[{100 * g['ci'][0]:.1f}, {100 * g['ci'][1]:.1f}].",
            f"- Shortcut classifiers, AUROC on test (allowed: {s['shortcuts']['max']}): format "
            f"{s['shortcuts']['format']:.3f}, topic {s['shortcuts']['topic']:.3f}.",
            "- Two more training seeds, test-only generators / false alarms on 2022 mail: " + "; ".join(
                f"{100 * v['test_only']['flagged']:.1f} / {100 * v['fpr_2022']['flagged']:.1f}"
                for v in s["spread"].values()) + "."]
    if s["raw_a1"]["n"]:
        r = s["raw_a1"]
        out += [f"- A1 on the emails as received, not normalised: {100 * r['test_only']:.1f}% of the test-only "
                f"generators' emails, {100 * r['fpr_2022']:.1f}% false alarms on 2022 mail, AUROC {r['auroc']:.3f}."]
    return "\n".join(out) + "\n"
