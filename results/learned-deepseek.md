# A learned deepseek-v4-flash prompt, tested held-out (prereg/2026-11-30-learned-prompt.md)

Trained on the derive half with desklib's scores; evaluated once per text on the eval half with no detector access: 245 human vs 245 AI texts (300 words).

- **L1 (optimized: desklib no better than chance): refuted**
- **L2 (fewshot: desklib no better than chance): refuted**
- **L5 (optimized_domain: desklib no better than chance): refuted**
- **L3 (optimized lowers desklib AUROC vs control): supported** (difference CI [-0.023, -0.008])
- **L4 (fewshot lowers desklib AUROC vs control): refuted** (difference CI [-0.001, 0.000])
- **L6 (optimized_domain lowers desklib AUROC vs control): supported** (difference CI [-0.014, -0.002])
- optimized: 245 rewrites, 4 wrong length, 1 unusual characters, 12 fail the task judge, 118 fail the meaning judge; 110 finals are rewrites
- optimized_domain: 245 rewrites, 13 wrong length, 1 unusual characters, 53 fail the task judge, 112 fail the meaning judge; 66 finals are rewrites
- fewshot: 245 rewrites, 11 wrong length, 1 unusual characters, 2 fail the task judge, 81 fail the meaning judge; 150 finals are rewrites
- control: 245 rewrites, 9 wrong length, 1 unusual characters, 1 fail the task judge, 99 fail the meaning judge; 135 finals are rewrites

AUROC and TPR@1% [95% CI] per arm (eval half).

| detector | original | control | fewshot | optimized | optimized_domain |
|---|---|---|---|---|---|
| desklib | 1.000 / 100.0 [100.0, 100.0] | 1.000 / 99.2 [95.9, 100.0] | 1.000 / 99.6 [95.1, 100.0] | 0.985 / 84.5 [75.1, 89.4] | 0.992 / 94.7 [89.0, 97.2] |
| fastdetectgpt | 1.000 / 100.0 [100.0, 100.0] | 0.976 / 80.8 [67.8, 88.2] | 0.947 / 69.0 [57.6, 77.6] | 0.967 / 75.1 [64.0, 83.3] | 0.989 / 90.6 [82.9, 95.1] |
| binoculars | 1.000 / 100.0 [100.0, 100.0] | 0.974 / 77.2 [64.8, 86.2] | 0.946 / 64.5 [54.1, 75.9] | 0.956 / 66.5 [56.2, 76.8] | 0.984 / 84.5 [76.4, 91.4] |
| superannotate | 0.985 / 40.6 [0.0, 99.2] | 0.978 / 26.6 [0.0, 84.1] | 0.977 / 29.5 [0.0, 83.6] | 0.855 / 20.1 [0.0, 55.7] | 0.938 / 27.9 [0.0, 72.5] |

## Training (batch of 24 derive-half texts, mean desklib score)

- iteration 0 candidate 0: 0.9834
- iteration 1 candidate 0: 0.9869
- iteration 1 candidate 1: 0.9715
- iteration 1 candidate 2: 0.9641
- iteration 1 candidate 3: 0.9362
- iteration 2 candidate 0: 0.9577
- iteration 2 candidate 1: 0.9879
- iteration 2 candidate 2: 0.9955
- iteration 2 candidate 3: 0.9760
- iteration 3 candidate 0: 0.9866
- iteration 3 candidate 1: 0.9350
- iteration 3 candidate 2: 0.9846
- iteration 3 candidate 3: 0.9956
- iteration 4 candidate 0: 0.9998
- iteration 4 candidate 1: 0.8397
- iteration 4 candidate 2: 0.9975
- iteration 4 candidate 3: 0.8584
- iteration 5 candidate 0: 0.9727
- iteration 5 candidate 1: 0.9087
- iteration 5 candidate 2: 0.9607
- iteration 5 candidate 3: 0.9858
- iteration 6 candidate 0: 0.8536
- iteration 6 candidate 1: 0.8861
- iteration 6 candidate 2: 0.8404
- iteration 6 candidate 3: 0.9544
- iteration 7 candidate 0: 0.9942
- iteration 7 candidate 1: 0.9918
- iteration 7 candidate 2: 0.8789
- iteration 7 candidate 3: 0.9752
- iteration 8 candidate 0: 0.9851
- iteration 8 candidate 1: 0.8613
- iteration 8 candidate 2: 0.9645
- iteration 8 candidate 3: 0.9968

## Optimized instruction (iteration 4, training mean 0.8397)

```
Rewrite the text so it reads like something a real person actually wrote—not an AI trying to sound human. The key is to avoid any sense of planned structure or logical flow. Ditch all obvious transitions (first, then, finally, also, however, therefore). Instead, let thoughts jump around, start in the middle of a sentence, leave some ideas unfinished, then circle back later. Use sentence fragments, run-ons, and abrupt topic shifts. Mix personal reactions with facts in a random order—don’t embed them neatly. Repeat yourself sometimes. Add offhand comments that don’t directly support the main point (e.g., "I don’t know why I remember that" or "Maybe that’s just me"). Use casual filler like "like", "you know", "whatever", but not too often. Avoid hedging that sounds practiced (like "I guess" or "sort of" every sentence). Instead, sound plain and slightly distracted—as if you’re telling a friend about it while doing something else. Keep all original facts, claims, and examples, but present them in a jumbled, non-linear way. Do not introduce typos, misspellings, or weird characters. The goal is to sound human—imperfect, messy, and unorganized.
```

## Optimized instruction for essay_native (iteration 7, training mean 0.9325)

```
Rewrite the text as if you’re typing fast and not re-reading. Make genuine typos (common misspellings like “becasue”, “definately”, “recieve”), skip punctuation, use lowercase where uppercase should be, and let sentences run on or stop abruptly. Drop words like “the” or “a” occasionally, switch tenses, and leave a thought unfinished—like “I think the point is but anyway.” Use natural hesitations: repeat a word once or twice (“it it’s just that”), add an “I mean” or “you know” in the middle, but don’t overdo it. Include a short personal aside that feels offhand—like mentioning a cousin or a memory—but don’t explain it fully. Avoid any clear structure: no introduction, no conclusion, no logical progression. Just start writing the main points and stop as if you got interrupted. Do not use any markers of rewriting (“so yeah”, “anyway that’s it”). The goal is to sound like a raw, unedited human draft—with all the little quirks and carelessness that come from typing in a hurry. Do not use any formatting tricks or special characters; just plain English with natural errors.
```

## Optimized instruction for essay_nonnative (iteration 6, training mean 0.9035)

```
Rewrite the text so it sounds like a real person typing fast, without worrying about grammar or polish. Use messy, run-on sentences and fragments. Let thoughts jump around, repeat yourself, and trail off. Include personal asides like “you know,” “I mean,” “honestly,” “like,” “yeah,” but only where they feel natural. Don’t try to keep verb tenses or subject‑verb agreement consistent—make mistakes like “he were” or “she don’t.” Leave out words sometimes, use wrong prepositions, and let punctuation be sloppy (lots of commas where they don’t belong, no periods, random capitalization). Keep all original facts and arguments, but present them in an emotional, disorganized order—no neat topic sentences, no clear structure. Add small, irrelevant personal details or reactions (e.g., “ugh,” “that’s so annoying,” “I don’t know why I’m even saying this”). Use simple, everyday vocabulary. Don’t deliberately misspell words or use odd characters—just type naturally, as if you’re tired or distracted. The goal is to sound completely unpolished and human, like a real person venting or chatting, not like someone trying to imitate messy writing.
```

## Optimized instruction for iclr (iteration 8, training mean 0.1409)

```
Rewrite the text as a distracted expert scribbling random notes during a boring talk. Use short, disconnected bursts—fragments, run-ons, sudden topic jumps, mid-sentence breaks. Never build an argument; just blurt out isolated observations, then drop them. Mix technical complaints with completely irrelevant tangents (e.g., “the coffee here is terrible,” “this graph reminds me of my cat”). Repeat yourself, contradict yourself without warning (“wait no,” “actually maybe not”). Add lots of hesitation noise: “uh,” “hmm,” “I guess,” “whatever,” “so yeah,” “anyway.” Avoid any logical connectors like “but,” “however,” “therefore”—just slap thoughts side by side. Do not try to critique, defend, or evaluate the paper’s claims; only mention them as passing remarks. Let your mind wander to unrelated personal thoughts, then snap back. End without any conclusion. Keep all original facts, claims, and examples, but present them as if you barely care. Aim for the rhythm of someone zoning in and out. The result must feel chaotic, random, and genuinely tired—no hint of structure or polish.
```

## Optimized instruction for wikipedia (iteration 8, training mean 0.7356)

```
Rewrite the text as if spoken by a tired, slightly distracted person who knows the gist but doesn't care about precision. Let the narration wander: toss in offhand opinions, irrelevant asides, or small tangents (“that reminds me of…”). Vary sentence length and structure—some run-on, some clipped. Use natural disfluencies like “like,” “you know,” “I mean,” “wait,” “actually,” but don’t overdo any one filler. Let the speaker occasionally contradict themselves or change their mind (“or maybe it was the other way around”). Add small emotional reactions (“weird, right?”). Keep the core facts, sequence, and main claims intact, but introduce a few minor, plausible errors (specifics like numbers, names, or years) as if memory is fuzzy. Avoid any paragraph breaks; just a single block of text with no clear beginning or end. The tone should feel casual, slightly sloppy, and unpolished—like a friend explaining something over coffee, not performing or organizing. The goal is a text that reads as genuinely human, not a caricature of human speech.
```
