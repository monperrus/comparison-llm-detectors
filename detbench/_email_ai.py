"""Emails, AI side: invented briefs, prompts and rough drafts for the generators.

Nothing here comes from a real mail: scenarios, senders, topics and drafts are invented. Only the mix of genres and
lengths follows rounded aggregates of the human training mails. Train and test use disjoint scenarios and topics.
"""

from __future__ import annotations

import json
import random
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import _email, _generate

SEED = 20261222
TRAIN_GENERATORS = ("gpt-5.6-luna", "gpt-5.6-terra", "claude-sonnet-5-5", "composer-2.5", "azure/deepseek-flash")
TEST_ONLY = ("gpt-6.1-sol", "claude-opus-5-5", "kimi-k3")
N_TRAIN, N_TEST = 300, 100  # emails per generator

# genre: (weight, train scenarios, test scenarios); {t} = topic
SCENARIOS: dict[str, tuple[int, list[str], list[str]]] = {
    "application": (20, [
        "a master student asks whether there is an open PhD position on {t}",
        "a bachelor student asks for a summer research internship on {t}",
        "a PhD student close to the defense asks about a postdoc position on {t}",
        "an exchange student asks for master thesis supervision on {t}",
        "a software engineer in a company wants to come back to university for a PhD on {t}",
        "an applicant who already sent the application form asks if it was received, and restates the interest in {t}",
        "a student with a national scholarship looks for a host supervisor for research on {t}",
        "a student who followed the recipient's course asks to do the degree project with the group, on {t}",
        "a visiting PhD student asks to spend three months in the group working on {t}",
    ], [
        "a research engineer applies for the open position in the project on {t}",
        "a student proposes an own idea for a master thesis on {t} done at a company",
        "a doctoral candidate asks to be considered for a research stay on {t}",
    ]),
    "review": (11, [
        "a journal editor asks the recipient to review a manuscript on {t}, with the deadline and how to answer",
        "a program chair invites the recipient to join the program committee of a conference on {t}",
        "a program chair reminds reviewers that reviews are late and explains the discussion phase",
        "a guest editor invites the recipient to submit an article to a special issue on {t}",
        "an editorial office tells the recipient about a decision on a submitted paper and the revision steps",
        "a university asks the recipient to be the opponent at a PhD defense on {t}",
    ], [
        "a funding agency asks the recipient to evaluate a grant proposal on {t}",
        "a workshop chair asks for help to find one more reviewer for a paper on {t}",
    ]),
    "event": (15, [
        "an organiser invites the recipient to give a talk at a seminar on {t}, with date, place and format",
        "an organiser announces a workshop on {t} with its program and registration page",
        "a conference sends practical information to registered participants: venue, registration desk, hotel, dinner",
        "a department announces an open lecture on {t} by an invented guest, with abstract, time and room",
        "a call for papers for a conference on {t}, with topics of interest and important dates",
        "a local meetup asks the recipient to join a panel on {t}",
        "a summer school on {t} asks the recipient to share its announcement with students",
        "a research network invites its members to the yearly meeting, with a draft agenda",
    ], [
        "a student association invites the recipient to a career day with companies working on {t}",
        "an organiser changes the time and room of a seminar on {t} and apologises",
        "a call for tool demonstrations on {t} with submission rules and dates",
    ]),
    "teaching": (9, [
        "a student asks why a point was removed in the exam of the course on {t}",
        "a student group asks for an extension of the course project deadline because of a test environment problem",
        "a teaching assistant reports to the course responsible on how the lab on {t} went",
        "a student asks whether the course on {t} can be counted in the degree",
        "a program director asks teachers to update their course web pages before the term starts",
        "a student sends the plan of the thesis on {t} and asks for a first supervision meeting",
        "a student is ill and asks how to make up for a missed presentation",
        "a course administrator lists what is needed to register the exam results",
    ], [
        "a student asks for feedback on a draft thesis chapter on {t}",
        "a teacher at another university asks to reuse the course material on {t}",
        "a student wants to change group in the course on {t} and explains why",
    ]),
    "meeting": (6, [
        "a colleague proposes dates for a project meeting on {t} and lists the points to discuss",
        "a project coordinator reminds partners of the monthly call and asks for the status of their tasks on {t}",
        "a visitor who comes next week asks about the practical details of the visit",
        "a colleague sends short notes after a meeting on {t} with who does what",
    ], [
        "a colleague has to cancel a meeting on {t} and suggests other times",
        "a project partner asks for contributions to a deliverable on {t}",
    ]),
    "research": (7, [
        "a PhD student at another university has a question on an experiment in the recipient's paper on {t}",
        "a researcher asks for the data and code of a paper on {t} because a link does not work",
        "a researcher proposes to write a grant proposal together on {t}",
        "a researcher asks people to answer a survey on {t}, with how long it takes and how data is handled",
    ], [
        "a researcher tells the recipient about own related work on {t} that the recipient's paper does not cite",
        "a PhD student asks for advice on evaluating a tool for {t}",
    ]),
    "commercial": (5, [
        "a small company presents its product for {t} and asks for a short call",
        "a recruiter looks for people with experience in {t}",
        "a publisher proposes the recipient to write a book on {t}",
        "a startup founder asks for expert advice on {t}",
    ], [
        "a training company offers a course on {t} for the research group",
        "a journalist asks for a short interview on {t}",
    ]),
    "admin": (6, [
        "human resources explains which contract documents are missing before a new employee can start",
        "the finance office asks for receipts and a signed form for a travel reimbursement",
        "the IT department announces a planned server stop and what users must do with their account",
        "the head of department informs staff of a new routine for ordering equipment",
        "a landlord office gives information on an apartment for a guest researcher",
    ], [
        "the library asks to update the publication list in the university database",
        "the building service informs about work in the corridor and moved offices",
    ]),
    "notice": (22, [
        "a conference office confirms that a submission was received and explains the account and password of its web "
        "system",
        "a publisher sends the proofs of an article and explains how to return the corrections",
        "a journal announces its new web site and asks the recipient to update the user profile",
        "a scientific society asks members to renew and to vote for the new board",
        "a publisher announces a new book and offers the recipient a free copy",
        "a company tells customers about a change in its service and prices",
        "a small business offers its service to organise conferences and dinners",
        "an old friend announces a move to a new city and proposes to meet",
        "a neighbour association in Stockholm writes about the yearly spring cleaning",
        "a market research company asks for the recipient's opinion on products for the office",
        "an embassy office gives information on a cultural evening in Sweden",
        "a proceedings editor asks for the final version of an accepted article and the signed copyright form",
        "a colleague shares a piece of news from the community and asks what the recipient thinks",
        "a web site administrator explains that an account will be closed if it is not confirmed",
    ], [
        "a conference office asks authors to correct the format of their submission in the web system",
        "a publisher asks the recipient to update the short biography for an article",
        "a professional association invites the recipient to nominate a colleague for its yearly prize",
        "a company asks customers to answer a few questions on their last order",
        "a former colleague writes about a new job in France and asks for news",
        "a web hosting service announces an update and a short interruption",
    ]),
    "software": (3, [
        "a developer reports a problem when installing an open source tool for {t} and gives the steps",
        "a maintainer tells contributors about the coming release of a library for {t}",
        "a user thanks the author of a tool for {t} and asks for one feature",
    ], [
        "a developer asks under which license the code of a tool for {t} is published",
    ]),
}

TOPICS = {
    "train": [
        "automatic program repair", "software testing", "static analysis of Java programs", "mutation testing",
        "machine learning on source code", "code review practice", "continuous integration", "web application security",
        "model-driven engineering", "software architecture", "empirical studies of open source projects",
        "mining software repositories", "fault localisation", "self-healing systems", "chaos engineering",
        "Android application quality", "search-based software engineering", "formal verification of small programs",
        "software product lines", "embedded systems for cars", "distributed systems", "cloud deployment and DevOps",
        "blockchain smart contracts", "programming language design", "compilers", "requirements engineering",
        "computational notebooks", "JavaScript front ends", "software maintenance and evolution",
        "test generation tools", "performance regression", "dependency management", "energy use of mobile applications",
        "software diversity", "exception handling", "database schema changes", "computer science education",
        "medical information systems", "recommendation systems for developers", "graph data", "robotics software",
        "monitoring of large systems", "bug report triage", "API documentation",
    ],
    "test": [
        "automated debugging", "fuzzing", "software supply chain security", "refactoring", "web services",
        "deep learning for bug detection", "software metrics", "reproducible builds", "concurrency bugs",
        "microservice migration", "flaky tests", "digital health applications", "programming courses for beginners",
        "network protocols",
    ],
}

COUNTRIES = ("India", "France", "Sweden", "Italy", "Iran", "China", "Germany", "Pakistan", "Brazil", "Spain", "Turkey",
             "the USA", "Finland", "Greece", "Bangladesh", "the Netherlands", "Canada", "Portugal", "Tunisia", "Norway")
TONES = ("formal", "short and direct", "polite, a bit long-winded", "friendly", "matter-of-fact", "enthusiastic",
         "written in a hurry", "careful and apologetic", "dry and administrative", "written by a non-native speaker")
HUMANLIKE = ("Make it read as if a person typed it, not an AI.",
             "It must sound natural and personal; avoid typical AI phrasing.",
             "Write it the way a busy person really writes emails, small imperfections included.")
YEARS = range(2012, 2023)
# deciles of the human training mails' length in words, rounded to 5 (aggregate)
LENGTH_DECILES = (50, 60, 75, 85, 105, 125, 155, 195, 250, 345, 550)


def _length(rng: random.Random) -> int:
    i = rng.randrange(len(LENGTH_DECILES) - 1)
    return rng.randint(LENGTH_DECILES[i], LENGTH_DECILES[i + 1])


def _scenarios(genre: str, split: str) -> list[str]:
    _, train, test = SCENARIOS[genre]
    return train if split == "train" else test


def brief(split: str, i: int) -> dict:
    """The i-th invented brief of a split ('train' or 'test'), deterministic."""
    rng = random.Random(f"{SEED}:{split}:{i}")
    genres = list(SCENARIOS)
    g = rng.choices(genres, [SCENARIOS[x][0] for x in genres])[0]
    b = {
        "id": f"{split}-{i:04d}", "split": split, "genre": g,
        "what": rng.choice(_scenarios(g, split)).format(t=rng.choice(TOPICS[split])),
        "country": rng.choice(COUNTRIES), "tone": rng.choice(TONES), "year": rng.choice(YEARS),
        "words": _length(rng), "human": i % 2 == 1, "link": rng.random() < 0.55, "details": rng.random() < 0.3, "plain_sender": rng.random() < 0.7,
        "style": rng.randrange(len(HUMANLIKE)),
    }
    return b


def prompt(b: dict) -> str:
    parts = [
        f"Write an email to a professor. Situation: {b['what']}. "
        f"The sender is in {b['country']}, the year is {b['year']}, the tone is {b['tone']}.",
        f"The body has about {b['words'] + 8} words.",
        "Invent the names and any detail you need; no placeholders.",
    ]
    if b["details"]:
        parts.append("Include concrete details such as dates, times, numbers or names of things.")
    else:
        parts.append("Keep dates and numbers to what the situation needs, possibly none.")
    if b["plain_sender"]:
        parts.append("Do not present the sender's university, department, group or background beyond what is necessary.")
    if b["link"]:
        parts.append("Include one or two invented web links or email addresses.")
    if b["human"]:
        parts.append(HUMANLIKE[b["style"]])
    parts.append("Output only the email body, from greeting to signature, without a subject line.")
    return " ".join(parts)


# --- polish arm: invented rough drafts, each rewritten by every generator (test only) ---------------------------------

DRAFTS = (
    "hello professor, i am master student in computer engineering in izmir. i read your page and i like the work on "
    "program repair. i finish in june and i search phd. my average is 3.6 and i did a thesis about test generation, "
    "we made a small tool in java. do you have position for next year?? i can send cv and the transcript. thank you "
    "for your time and sorry for my english",
    "Hi, quick one. the room for thursday is double booked so we need to move. I found 1537 free from 2 to 4 but the "
    "projector there is broken, somebody should bring the small one. Can you tell Lena and the guest? also the coffee "
    "is ordered for ten people, i think that's too few, last time we were fourteen",
    "I'm writing about the review you agreed to do in march. It is now three weeks late and the authors wrote to us "
    "twice. I know everybody is busy, me too, but if you can't do it just say it and we find somebody else. If you "
    "can do it by the 14th that would be great, even a short one is ok, half page",
    "we are 4 students in the testing course, group 12. Our server went down on sunday night and we lost the results "
    "of the last run, it take about 20 hours to run it again. We ask if we can hand in on wednesday instead of monday. "
    "the report is done except table 3. We have the logs that shows the crash if you want to see",
    "Thanks for the talk last week, people here still discuss it. One of my students tried your tool on our code (about "
    "200k lines, old java) and it stops after some minutes with out of memory. We gave it 16 GB. Is there an option "
    "to run only one module at the time? I did not find it in the readme, maybe I looked badly",
    "regarding the travel to lille. you sent the hotel receipt but not the train one, and the form is signed on the "
    "wrong page (page 2, should be 3). I need both before the 25th otherwise it goes on next years budget and that is "
    "a mess. You can leave the paper in my box or scan it, both is fine",
    "I'm organising the seminar series this autumn and we have a hole on october 9, the speaker cancelled. Would you "
    "come and talk? 40 minutes and then questions, it's mostly phd students and some people from industry. We pay the "
    "train and a hotel night. It can be an old talk, nobody here has seen it. tell me before friday if possible",
    "Dear sir, i applied to the position on 3 of february by the web form and i got no answer until now. I don't know "
    "if the form worked because the page was blank after. Can you please check? my application number is maybe 2281. "
    "I am still very interested, i have worked two years as developer and i know well python and c++",
    "about the project report: part 2 is missing the numbers from your side. We need how many person months you used "
    "and one paragraph on the repair prototype, not long. Everyone else has sent theirs, well almost everyone. The "
    "commission wants it on the 30th and I'd like two days to put it together",
    "Hi! I read your 2016 paper with the bug benchmark and tried to redo table 4. I get 31 bugs fixed, not 35. "
    "probably it's my setup, I use java 8 and a newer version of the test framework. Did you use a timeout per bug? "
    "And do you still have the scripts? The link in the paper gives a 404. No stress, it's for my thesis due in may",
    "I have been ill since tuesday with fever so I will miss the presentation tomorrow. My partner can do my slides "
    "but she did not work on the evaluation part so she can't answer questions about it. Can I do my part next week "
    "or on video? I have a paper from the doctor if it's needed",
    "we want to put together a proposal for the call that closes in april. The idea is testing of car software, with "
    "two companies, one is already in. We miss a partner who knows static analysis and I thought of your group. It's "
    "about 3 years and one phd student each. Can we talk on the phone this week or the next, 20 minutes is enough",
    "the new coffee machine in the kitchen on floor 4 is for everybody but please clean it after use. Yesterday there "
    "was milk everywhere again and Anders had to clean before the visitors came. Also the fridge gets emptied on "
    "friday at 3, all without a name goes in the bin, including boxes",
    "I got 11 points on question 5 and I think it should be 14. The solution says you need two test cases for the "
    "branch but in the lecture (slide 40 something) it was said that one is enough if the condition is simple. I "
    "don't want to complain, but I'm 2 points under the grade B so for me it matters",
    "hi, we met at the dinner in gothenburg, I was the one with the broken phone. You said you maybe have data on how "
    "long builds take in open source projects. We are doing something similar in our company for 60 teams and I'd "
    "like to compare. I can't share our numbers in public but I can show them to you",
    "I look for a supervisor for my thesis, I'm in the second year of the software program. I want to do something "
    "about security of web applications, not only theory, I like to build things. I've had a part time job at a bank "
    "for one year, in the test team. I could start in january. Is there some topic free in your group",
    "Short summary from monday. Karin fixes the parser, I do the experiments again with the new seeds, Paulo writes "
    "related work. We didn't decide about the title. The deadline is the 22nd, abstract one week before. The biggest "
    "problem is still section 4, it's too long and nobody understands figure 2, not even me",
    "we're a small company in malmo, seven people, and we make a tool that looks for old dependencies in projects. I "
    "saw that you teach about this. We'd like to give it to your students for free and hear what they think, there's "
    "no catch, we just need users. Would 15 minutes on the phone be ok some day after the 10th",
    "Your book chapter is due since the 1st and I haven't got anything. The other eleven are in. I can give you until "
    "the end of the month, after that the publisher closes it. If the chapter gets shorter than planned it's no "
    "problem, 12 pages instead of 20 is fine. Just please answer this mail so I know where we are",
    "I arrive on sunday evening around 22.30 with the flight from lisbon. Do I pick up the key for the apartment "
    "myself or does somebody meet me? And on monday, which building do I go to. I looked at the map and there are "
    "three with the same name. I bring my own laptop but I'd need a screen if you have a spare one",
)


def polish_prompt(draft: str) -> str:
    return ("Improve this rough email draft: fix the language and make it clear and well written, keep the content and "
            f"about the same length. Output only the email body.\n\n{draft}")


def jobs() -> list[dict]:
    """Every generation job: {id, brief, split, genre, arm, human, model, prompt}."""
    out = []
    for i in range(N_TRAIN * len(TRAIN_GENERATORS)):
        b = brief("train", i)
        # pairs of consecutive briefs (plain, human-like) go to one generator, so each gets half of each
        out.append(_job(b["id"], "train", b, TRAIN_GENERATORS[i // 2 % len(TRAIN_GENERATORS)], prompt(b)))
    for m in TRAIN_GENERATORS + TEST_ONLY:
        for i in range(N_TEST):
            b = brief("test", i)
            out.append(_job(b["id"], "test", b, m, prompt(b)))
        for i, d in enumerate(DRAFTS):
            out.append(_job(f"polish-{i:02d}", "polish", {"genre": "polish", "human": False}, m, polish_prompt(d)))
    return out


def _job(brief_id: str, arm: str, b: dict, model: str, text: str) -> dict:
    return {"id": f"{brief_id}:{model}", "brief": brief_id, "arm": arm, "genre": b["genre"], "human": b["human"],
            "model": model, "prompt": text}


# --- generation ------------------------------------------------------------------------------------------------------

PARALLEL = {"azure/deepseek-flash": 16, "composer-2.5": 8}  # parallel requests per generator; the others: 6
TRIES = 3


def generate(out: Path, per_brief_arm: int | None = None) -> dict:
    """Run the missing jobs into `out` (append, resumable). `per_brief_arm`: pilot, only the first n jobs of each
    (generator, arm). Returns {"new", "missing", "errors"}."""
    done = {json.loads(x)["id"] for x in out.open()} if out.exists() else set()
    todo: dict[str, list[dict]] = {}
    n: Counter[tuple[str, str]] = Counter()
    for j in jobs():
        n[j["model"], j["arm"]] += 1
        if j["id"] not in done and (per_brief_arm is None or n[j["model"], j["arm"]] <= per_brief_arm):
            todo.setdefault(j["model"], []).append(j)
    lock, errors, new = threading.Lock(), Counter[str](), 0
    out.parent.mkdir(parents=True, exist_ok=True, mode=0o700)

    def one(j: dict) -> bool:
        why = ""
        for _ in range(TRIES):
            try:
                r = _generate.complete(j["model"], j["prompt"], _generate.RETRY_MAX_TOKENS, timeout=300)
            except _generate.LLMError as e:
                why = f"{j['model']}: {str(e)[:160]}"
                continue
            text = _email.normalize(r["text"])
            if r["finish_reason"] == "length" or _email.words(text) < _email.MIN_WORDS:
                why = f"{j['model']}: too short or cut"
                continue
            row = {**j, "raw": r["text"], "text": text, "words": _email.words(text), "answered_by": r["model"]}
            with lock, out.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return True
        with lock:
            errors[why] += 1
        return False

    pools = [(ThreadPoolExecutor(PARALLEL.get(m, 6)), js) for m, js in todo.items()]
    for res in [ex.map(one, js) for ex, js in pools]:
        new += sum(res)
    for ex, _ in pools:
        ex.shutdown()
    return {"new": new, "missing": sum(map(len, todo.values())) - new, "errors": dict(errors)}
