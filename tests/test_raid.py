"""Tests of the RAID dataset preparation: eligibility, sampling, generator choice."""

from __future__ import annotations

import gzip
import json

from detbench import _raid as rd

LONG = " ".join(f"Sentence number {i} is here." for i in range(70))  # 350 words
SHORT = "Too short."


def _rows(n_docs: int, short_for: str | None = None) -> list[dict]:
    rows = []
    for dom in rd.DOMAINS:
        for i in range(n_docs):
            hid = f"{dom}-{i}"
            rows.append({"id": hid, "source_id": hid, "model": "human", "domain": dom, "title": "t", "prompt": "",
                         "generation": LONG})
            for m in rd.GENERATORS:
                text = SHORT if (m == short_for and i == 0) else LONG
                rows.append({"id": f"{hid}-{m}", "source_id": hid, "model": m, "domain": dom, "title": "t",
                             "prompt": f"Write about {hid}", "generation": text})
    return rows


def test_documents_need_every_unit(tmp_path) -> None:
    docs = rd.documents(_rows(3, short_for="gpt4"))
    assert len(docs) == 4 * 2 and all(not k.endswith("-0") for k in docs)


def test_prepare_samples_per_domain(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rd, "N_PER_DOMAIN", 2)
    (tmp_path / "raid").mkdir()
    with gzip.open(tmp_path / "raid" / "raid-none.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in _rows(5))
    n = rd.prepare(tmp_path)
    assert n["documents"] == 8 and n["candidates"] == 24
    hum = rd._read(tmp_path / "raid" / "humans.jsonl")
    cand = rd._read(tmp_path / "raid" / "candidates.jsonl")
    assert {h["doc"] for h in hum} == {c["doc"] for c in cand}
    assert all(c["task"].startswith("Write about") for c in cand)


def test_choose_rule() -> None:
    m = {"deepseek-v4.1-flash": {"tpr": 0.95, "auroc": 0.98}, "Qwen3.8-27B": {"tpr": 0.95, "auroc": 0.98}}
    assert rd.choose(m) == "deepseek-v4.1-flash"  # tie on TPR and AUROC: RECENT order
    m["Qwen3.8-27B"]["auroc"] = 0.99
    assert rd.choose(m) == "Qwen3.8-27B"
    m["deepseek-v4.1-flash"]["tpr"] = 0.99
    assert rd.choose(m) == "deepseek-v4.1-flash"


def test_recent_prompts_and_ingest(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(rd, "N_PER_DOMAIN", 2)
    (tmp_path / "raid").mkdir()
    with gzip.open(tmp_path / "raid" / "raid-none.jsonl.gz", "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in _rows(5))
    rd.prepare(tmp_path)
    ps = rd.gen_prompts(tmp_path)
    assert len(ps) == 8 and ps[0]["prompt"].endswith("Write about 350 words. Output only the text itself, with no "
                                                      "title, heading or comment.")
    docs = [p["doc"] for p in ps]
    rd._write(tmp_path / "raid" / "gen-deepseek-v4.1-flash.jsonl", [{"key": k, "raw": LONG} for k in docs])
    rd._write(tmp_path / "raid" / "gen-Qwen3.8-27B.jsonl", [{"key": k, "raw": SHORT} for k in docs[:1]])
    assert rd.ingest_recent(tmp_path) == {"deepseek-v4.1-flash": 8, "Qwen3.8-27B": 0}
    assert all(c["id"].endswith("|deepseek-v4.1-flash@300") for c in rd._read(tmp_path / "raid" / "recent.jsonl"))
