# Possible extensions

*Written 2026-12-12. The project is finished; none of this is needed to write it up. Plan: understand the work, write the article, and come back here afterwards if it still looks interesting.*

## The three ideas, in the order I'd try them

### 1. Let the 4B show its working on two-hop questions (about 1 day)

- **Why:** writing out its calculations took the 4B from 4.6% to 95% on the arithmetic variants (phase 36, finding 98). Two-hop questions are also answered in one go, so those scores may be too low for the same reason.
- **What is already known against it:** phase 7 tried a short form, "Entity: … / Answer: …". It gained 3 targets and broke 18 of the 36 two-hop answers the 4B knew (finding 25). Free-form reasoning with more room is what's untested.
- **How:** rerun the two-hop sets of phases 25 and 28 with a "think step by step, then Answer:" prompt, with memory off, with the gated memory, and for the full local system. `agent.final_answer` already reads the part after "Answer:".
- **What it could change:** the two-hop numbers (24.7% memory off, 55.4% for the local system), and whether the 12B is still needed for "step" questions.
- **Start from:** `agent.py` (prompt styles), `phase36.py`, `phase28.py`.

### 2. Use a different small model to answer (2–3 days)

- **Why:** every main result rests on Gemma 3 4B, checked once on Gemma 3 12B (phase 34). Another family, such as Llama, Qwen or Mistral, would show whether they hold elsewhere.
- **How:** repeat the core only: lessons against corrections (phases 2 and 4), the 0.7 gate, near-duplicates, two-hop use, and the one-record poisoning attack (phase 37). The question sets in `data/` can be reused, but which questions are "failures" changes with the model.
- **What it could change:** how general the article can claim to be.
- **Start from:** `llm_client.py` (`load_local`), `phase34.py` (the same exercise for the 12B), `phase63.py` (loading a non-Gemma model in 8 GB).

### 3. Real user corrections instead of trivia (a week or more)

- **Why:** closest to real use. Real corrections are vague, partly wrong, and about things without a single short answer.
- **How:** needs a new dataset and a new way to grade, since alias matching only works for short factual answers. That is most of the work.
- **What it could change:** whether the write policy is usable at all outside short facts. Its sanitizer only accepts answers of up to 8 words.

## Smaller leftovers

- Sparse autoencoders trained on the 8-bit model, so the features fit it (phase 33 used ones made for the full-precision model).
- A larger fresh near-duplicate set: the present ones are small enough that 2–4 items decide a prediction.
- A log that records who asked each question. Today someone who can both ask and correct gets 9 of 100 planted answers stored (phase 67, finding 139).
- An imperfect reviewer: the review queue was only ever tested with one who is always right.

## Getting back into the work, for the article

1. [WRITEUP.md](WRITEUP.md), start to finish: the whole argument in about 15 minutes.
2. [REPORT.md](REPORT.md): the same with the tables, the method (§2) and the limitations (§9). Closest in shape to an article.
3. [SUMMARY.md](SUMMARY.md): every claim with its finding number, every failed prediction, and the phase map.
4. [RESULTS.md](RESULTS.md): only to look up one finding by its number.

The results that carry the story:

| claim | numbers | finding |
|---|---|---|
| Self-written lessons hurt | 39 broken, 20 fixed over 500 questions | 6 |
| Storing the fact works, as a lookup | 126 of 129 failures fixed | 12 |
| A fixed gate removes the noise | 0 of 735 fresh answers broken | 15–16 |
| A stronger checker makes the fact usable as a step | two-hop 24.7% → 55.4% | 83 |
| Writing facts into the weights doesn't give that | LoRA halves two-hop accuracy | 87–89 |
| The memory can be poisoned | one record flips 93% of known answers | 100 |
| Checks before storing hold it, at a price | 3 of 506 targets; 63 of 256 genuine corrections at once | 137 |
