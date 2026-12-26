import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import is_llm_written as m


def test_threshold_is_the_published_one_and_exclusive():
    assert str(m.THRESHOLD) in (Path(__file__).parent.parent / "results/email-finetune.json").read_text()
    assert [m.verdict(s) for s in (None, 0.95, m.THRESHOLD, 0.9999)] == ["short", "human", "human", "LLM"]


def test_short_text_is_not_sent(tmp_path, monkeypatch, capsys):
    f = tmp_path / "a.txt"
    f.write_text("Too short.")
    monkeypatch.setattr(m, "score", lambda *_: 1 / 0)
    monkeypatch.setattr(sys, "argv", ["x", "--json", "--gpu-host", "h", str(f)])
    assert m.main() == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "short"
