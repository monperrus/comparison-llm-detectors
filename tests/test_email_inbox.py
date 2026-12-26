import json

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
    assert r["period"]["first"]["flagged"] == 0.5 and r["baseline_2022"]["first"]["flagged"] == 0
    assert r["by_quarter"]["2025 Q1"]["first"]["flagged"] == 1 and r["by_quarter"]["2025 Q2"]["first"]["flagged"] == 0


def test_share_counts_senders():
    s = b.share([{"addr": "x"}, {"addr": "x"}, {"addr": "y"}], np.array([True, True, False]))
    assert (s["senders"], s["senders_flagged"]) == (2, 1)
