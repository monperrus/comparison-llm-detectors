import json
import subprocess

import numpy as np

from detbench import _email_inbox as b

BODY = "The purple kettle of my uncle was on the roof and we have to paint it for the parade of singing turtles. " * 4


def mail(tmp_path, body=BODY, sender="Ann <ann@example.org>", **headers):
    p = tmp_path / f"m{len(list(tmp_path.iterdir()))}"
    h = {"From": sender, "To": "bob@example.org", "Date": "Mon, 03 Feb 2025 10:00:00 +0100", "Subject": "Draft",
         "Message-ID": "<1@example.org>", **{k.replace("_", "-"): v for k, v in headers.items()}}
    p.write_text("".join(f"{k}: {v}\n" for k, v in h.items()) + "\n" + body + "\n")
    return str(p)


def test_kinds(tmp_path):
    assert b.read_mail(mail(tmp_path))["kind"] == "first"
    assert b.read_mail(mail(tmp_path, Subject="Re: Draft"))["kind"] == "reply"
    assert b.read_mail(mail(tmp_path, In_Reply_To="<0@example.org>"))["kind"] == "reply"
    assert b.read_mail(mail(tmp_path, List_Id="<l.example.org>", Subject="Re: Draft"))["kind"] == "machine"
    assert b.read_mail(mail(tmp_path, sender="no-reply@example.org"))["kind"] == "machine"
    assert b.read_mail(mail(tmp_path, sender="alerts@example.org"))["kind"] == "machine"  # the training data's pattern
    assert b.read_mail(mail(tmp_path, Feedback_ID="1:x"))["kind"] == "machine"
    assert b.read_mail(mail(tmp_path, X_Campaign_ID="1"))["kind"] == "machine"
    assert b.read_mail(mail(tmp_path, Auto_Submitted="no (by hand)"))["kind"] == "first"


def test_status(tmp_path):
    assert b.read_mail(mail(tmp_path))["status"] == "scored"
    assert b.read_mail(mail(tmp_path, body="Thanks."))["status"] == "short"
    assert b.read_mail(mail(tmp_path, body="Je vous remercie pour le message et les documents que vous avez. " * 9))["status"] == "not_english"
    assert b.read_mail(mail(tmp_path, sender="x@monperrus.example"))["status"] == "own"
    assert b.read_mail(str(tmp_path / "none"))["status"] == "unreadable"


def test_quoted_text_of_a_reply_is_not_scored(tmp_path):
    assert b.read_mail(mail(tmp_path, body="Thanks.\n\n> " + BODY, Subject="Re: Draft"))["status"] == "short"
    italian = "Il giorno lun 3 feb 2025 alle ore 10:00 Ann <ann@example.org> ha scritto:"  # not known to _email.unquoted
    r = b.read_mail(mail(tmp_path, body=BODY + "\n\n" + italian + "\n\nThe earlier message of Ann was about blue ladders.",
                         Subject="Re: Draft"))
    assert r["status"] == "scored" and "ladders" not in r["text"] and "scritto" not in r["text"]


def test_report(tmp_path):
    (tmp_path / "inbox").mkdir()
    w = lambda p, rows: (tmp_path / p).write_text("".join(json.dumps(r) + "\n" for r in rows))
    w("index.jsonl", [{"set": "human-val", "sha": "v"}])
    w("scores-1.jsonl", [{"sha": "v", "score": 0.5}])
    base = {"status": "scored", "kind": "first", "set": "period"}
    w("inbox/mails.jsonl", [{**base, "sha": "a", "addr": "x", "date": "2025-02-03T00:00:00+00:00"},
                            {**base, "sha": "h", "addr": "y", "date": "2025-05-03T00:00:00+00:00"},
                            {**base, "sha": "h", "addr": "y", "date": "2022-05-03T00:00:00+00:00", "set": "2022"}])
    w("inbox/scores-1.jsonl", [{"sha": "a", "score": 0.9}, {"sha": "h", "score": 0.5}])
    r = b.report(tmp_path, 1)
    assert r["period"]["reply_clean"] == {"n": 0}
    assert r["period"]["first"]["flagged"] == 0.5 and r["baseline_2022"]["first"]["flagged"] == 0
    assert r["by_quarter"]["2025 Q1"]["first"]["flagged"] == 1 and r["by_quarter"]["2025 Q2"]["first"]["flagged"] == 0


def test_share_counts_senders():
    s = b.share([{"addr": "x"}, {"addr": "x"}, {"addr": "y"}], np.array([True, True, False]))
    assert (s["senders"], s["senders_flagged"]) == (2, 1)


def test_quoted_share():
    new = "I will bring the ladder and the green paint on Friday if the weather allows it for once"
    assert b.quoted_share(new + " " + BODY, ["> " + BODY.replace(" ", "\n> ", 3)]) > 0.5
    assert b.quoted_share(new, [BODY]) == 0
    assert b.quoted_share("Thanks.", [BODY]) == 0 and b.quoted_share(new, []) == 0


def test_replies_with_quoted_text_are_reported_apart(tmp_path):
    (tmp_path / "inbox").mkdir()
    w = lambda p, rows: (tmp_path / p).write_text("".join(json.dumps(r) + "\n" for r in rows))
    w("index.jsonl", [{"set": "human-val", "sha": "v"}])
    w("scores-1.jsonl", [{"sha": "v", "score": 0.5}])
    base = {"status": "scored", "kind": "reply", "set": "period", "date": "2025-02-03T00:00:00+00:00"}
    w("inbox/mails.jsonl", [{**base, "sha": "a", "addr": "x", "quoted": 0.05}, {**base, "sha": "h", "addr": "y", "quoted": 0.04},
                            {**base, "sha": "h", "addr": "z", "quoted": None}])
    w("inbox/scores-1.jsonl", [{"sha": "a", "score": 0.9}, {"sha": "h", "score": 0.1}])
    p = b.report(tmp_path, 1)["period"]
    assert [(p[k]["n"], p[k]["flagged"]) for k in ("reply", "reply_quoted", "reply_clean", "reply_unknown")] == [
        (3, 1 / 3), (1, 1.0), (1, 0.0), (1, 0.0)]


def test_unread_top(tmp_path, monkeypatch):
    d = tmp_path / "emails"
    d.mkdir()
    (d / "index.jsonl").write_text(json.dumps({"set": "human-val", "sha": "v"}) + "\n")
    (d / "scores-1.jsonl").write_text(json.dumps({"sha": "v", "score": 0.5}) + "\n")
    m = tmp_path / "mails"
    m.mkdir()
    paths = [mail(m, Subject="Low"), mail(m, body="Another " + BODY, Subject="High\x1b[2J"), mail(m, List_Id="<l>"),
             mail(m, body="Thanks.")]
    monkeypatch.setattr(b, "received", lambda q: paths)

    def ssh(cmd, stdin, **kw):
        rows = [json.loads(x) for x in stdin.read().splitlines()]
        calls.append(len(rows))
        out = "".join(json.dumps({"sha": r["sha"], "score": 0.9 if r["text"].startswith("Another") else 0.1}) + "\n" for r in rows)
        return subprocess.CompletedProcess(cmd, 0, out.encode(), b"")

    calls = []
    monkeypatch.setattr(b.subprocess, "run", ssh)
    r = b.unread_top(d, "gpu", 1, 10, "q")
    assert [(x["subject"], x["flagged"]) for x in r] == [("High[2J", True), ("Low", False)]
    assert b.unread_top(d, "gpu", 1, 1, "q") == r[:1]
    assert calls == [2]  # the second time every text has its score
