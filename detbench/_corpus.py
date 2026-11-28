"""Human corpus: 5 domains x 120 documents written before 2022-11-30, plus the 91 TOEFL essays.

Raw sources live in `data/raw/` (fetched by `detbench fetch`); output is `data/human.jsonl`.
Every row: id, domain, title, task, text, words, date, source.
"""

from __future__ import annotations

import gzip
import json
import random
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ._text import normalize, words

SEED = 20261128
PER_DOMAIN = 120
CUTOFF = datetime(2022, 11, 30, tzinfo=UTC)
MIN_WORDS = {"arxiv": 150, "iclr": 330, "essay_native": 330, "essay_nonnative": 330, "wikipedia": 330,
             "toefl": 50}
MAX_WORDS = 700
DOMAINS = ("arxiv", "iclr", "essay_native", "essay_nonnative", "wikipedia")
# Human-only extra set (no AI counterpart): Liang et al. TOEFL essays, for the FPR replication.
EXTRA = ("toefl",)

RAW_URLS = {
    "arxiv-abstracts.jsonl.gz": "https://huggingface.co/datasets/gfissore/arxiv-abstracts-2021/resolve/main/arxiv-abstracts.jsonl.gz",
    "iclr_2021.parquet": "https://huggingface.co/datasets/JerMa88/ICLR_Peer_Reviews_2021/resolve/main/data/iclr_2021.parquet",
    "persuade_train.csv": "https://huggingface.co/datasets/ruudra1/PERSUADE/resolve/main/persuade_corpus_2.0_train.csv",
    "ellipse_train.csv": "https://raw.githubusercontent.com/scrosseye/ELLIPSE-Corpus/main/ELLIPSE_Final_github_train.csv",
    "toefl_real_91.json": "https://raw.githubusercontent.com/Weixin-Liang/ChatGPT-Detector-Bias/main/Data_and_Results/Human_Data/TOEFL_real_91/data.json",
    "wiki_en_00000.parquet": "https://huggingface.co/datasets/legacy-datasets/wikipedia/resolve/main/data/20220301.en/train-00000-of-00041.parquet",
}


def _clean(text: str) -> str:
    return normalize(text)


def _cap(text: str) -> str:
    """Cut to at most MAX_WORDS words at a sentence boundary (keeps short texts whole)."""
    from ._text import sentences

    if words(text) <= MAX_WORDS:
        return text
    out, n = [], 0
    for s in sentences(text):
        if n + words(s) > MAX_WORDS:
            break
        out.append(s)
        n += words(s)
    return " ".join(out)


def _row(domain: str, ident: str, title: str, task: str, text: str, date: str, source: str) -> dict:
    text = _cap(_clean(text))
    return {
        "id": f"{domain}:{ident}",
        "domain": domain,
        "title": _clean(title),
        "task": task,
        "text": text,
        "words": words(text),
        "date": date,
        "source": source,
    }


def _sample(rows: list[dict], n: int = PER_DOMAIN) -> list[dict]:
    rows = sorted(rows, key=lambda r: r["id"])
    rng = random.Random(SEED)
    if len(rows) < n:
        raise ValueError(f"only {len(rows)} eligible rows, need {n}")
    return sorted(rng.sample(rows, n), key=lambda r: r["id"])


def arxiv(raw: Path) -> list[dict]:
    """CS abstracts with arXiv ids 1801-2112 (submitted 2018-2021)."""
    rows = []
    with gzip.open(raw / "arxiv-abstracts.jsonl.gz", "rt") as f:
        for line in f:
            d = json.loads(line)
            m = re.match(r"^(\d\d)(\d\d)\.\d+$", d["id"])
            if not m or not ("18" <= m.group(1) <= "21"):
                continue
            cats = " ".join(d.get("categories") or []).split()
            if not cats or not cats[0].startswith("cs."):
                continue
            text = _clean(d["abstract"])
            if words(text) < MIN_WORDS["arxiv"]:
                continue
            rows.append(_row("arxiv", d["id"], d["title"], "abstract", text,
                             f"20{m.group(1)}-{m.group(2)}", "gfissore/arxiv-abstracts-2021"))
    return _sample(rows)


def iclr(raw: Path) -> list[dict]:
    """ICLR 2021 official reviews; one review per paper; last modified before the cutoff."""
    df = pd.read_parquet(raw / "iclr_2021.parquet", columns=["paper_id", "title", "api_raw_review"])
    rows = []
    seen: set[str] = set()
    for pid, title, api in df.itertuples(index=False):
        if pid in seen:
            continue
        r = json.loads(api)
        mdate = datetime.fromtimestamp(r["tmdate"] / 1000, tz=UTC)
        text = r.get("content", {}).get("review", "")
        if mdate >= CUTOFF or words(text) < MIN_WORDS["iclr"]:
            continue
        seen.add(pid)
        rows.append(_row("iclr", r["id"], title, "peer_review", text, mdate.date().isoformat(),
                         "JerMa88/ICLR_Peer_Reviews_2021 (OpenReview)"))
    return _sample(rows)


def essay_native(raw: Path) -> list[dict]:
    """PERSUADE 2.0 essays by students whose ell_status is 'No' (collected 2010-2020)."""
    df = pd.read_csv(raw / "persuade_train.csv",
                     usecols=["essay_id", "full_text", "prompt_name", "assignment", "grade_level", "ell_status"])
    df = df.drop_duplicates("essay_id")
    df = df[df.ell_status == "No"]
    rows = [
        _row("essay_native", e, p, f"essay|grade {int(g)}|{a}", t, "<=2020", "PERSUADE 2.0 (ruudra1/PERSUADE)")
        for e, t, p, a, g in df[["essay_id", "full_text", "prompt_name", "assignment", "grade_level"]].itertuples(index=False)
        if words(str(t)) >= MIN_WORDS["essay_native"]
    ]
    return _sample(rows)


def essay_nonnative(raw: Path) -> list[dict]:
    """ELLIPSE essays by English language learners, grades 8-12 (collected before 2022)."""
    df = pd.read_csv(raw / "ellipse_train.csv", usecols=["text_id_kaggle", "full_text", "prompt", "grade"])
    rows = [
        _row("essay_nonnative", f"ellipse-{t}", p, f"essay|grade {int(g)}|{p}", x, "<=2022", "ELLIPSE corpus")
        for t, x, p, g in df[["text_id_kaggle", "full_text", "prompt", "grade"]].itertuples(index=False)
        if words(str(x)) >= MIN_WORDS["essay_nonnative"]
    ]
    return _sample(rows)


def toefl(raw: Path) -> list[dict]:
    """All 91 TOEFL essays of Liang et al. 2023 (human-only set, Amendment 2)."""
    data = json.loads((raw / "toefl_real_91.json").read_text())
    return [
        _row("toefl", f"toefl{i:03d}", "", "essay|TOEFL independent writing", d["document"],
             "<=2023", "Liang et al. 2023 TOEFL_real_91")
        for i, d in enumerate(data)
    ]


def _wiki_prose(text: str) -> str:
    """Lead and body paragraphs, stopping at reference-like sections; drops headings and lists."""
    out = []
    for para in text.split("\n"):
        p = para.strip()
        if p in {"See also", "References", "External links", "Notes", "Further reading", "Bibliography"}:
            break
        if words(p) < 15 or not p.endswith((".", "!", "?", '"')):
            continue
        out.append(p)
    return " ".join(out)


def wikipedia(raw: Path) -> list[dict]:
    """Articles of the 2022-03-01 English dump (first shard), >= 330 words of prose."""
    df = pd.read_parquet(raw / "wiki_en_00000.parquet", columns=["id", "title", "text"])
    rng = random.Random(SEED)
    idx = rng.sample(range(len(df)), 5000)
    rows = []
    for i in idx:
        r = df.iloc[i]
        prose = _wiki_prose(r.text)
        if words(prose) >= MIN_WORDS["wikipedia"]:
            rows.append(_row("wikipedia", r.id, r.title, "wikipedia_article", prose, "2022-03-01",
                             "legacy-datasets/wikipedia 20220301.en"))
    return _sample(rows)


LOADERS = {"arxiv": arxiv, "iclr": iclr, "essay_native": essay_native,
           "essay_nonnative": essay_nonnative, "wikipedia": wikipedia, "toefl": toefl}


def build(raw: Path) -> Iterator[dict]:
    for d in DOMAINS + EXTRA:
        yield from LOADERS[d](raw)
