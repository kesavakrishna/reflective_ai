# Can a small local model learn from its mistakes? — a write-up of reflective_ai (phases 1–30)

*2026-11-29. Standalone summary for readers new to the project. Every number links back to a numbered finding in [RESULTS.md](RESULTS.md); [SUMMARY.md](SUMMARY.md) has the per-phase detail.*

## The question

When a language model gets a factual question wrong and is told the right answer, can it do better next time, and on *other* questions, not just that one? We tried three ways for a frozen model to "learn": writing itself **lessons**, keeping a **memory** of corrected facts, and **editing its weights**. We then looked inside the model to see why each one behaved as it did.

## Setup

- **Model:** Gemma 3 4B instruct, 8-bit, greedy decoding, on an 8 GB laptop GPU. Phases 19–28 add Gemma 3 12B (4-bit) on the same laptop, and Kimi over the API as a reference checker.
- **Questions:** TriviaQA, in disjoint 250 + 250 splits, plus API-built sets of:
  - **paraphrases** (same question, reworded);
  - **two-hop questions**, where the corrected fact is one step;
  - **near-duplicates**, which reuse a stored question's wording but have a different answer.
  The last three sets were rebuilt fresh three times (phases 13/21, 25, 28).
- **Grading:** deterministic alias matching, with no LLM judge. Phase 1 found that the judge rubber-stamped wrong answers.
- **Method:** every phase from 4 on was pre-registered, with design and predictions written down before the run. Weight edits are compared against placebo edits and a random-perturbation floor. Failed predictions are reported alongside the rest, and SUMMARY.md lists them.

## What works: a gated, checked memory of corrected facts

The system that came out of 30 phases:

1. **After a failure, store the question and its correct answer** (not a lesson).
2. **At answer time, retrieve the nearest stored question** (MiniLM + FAISS) and consider it only if cosine ≥ 0.7.
3. **A 12B checker labels each fired retrieval** as the *same* question, a *step* toward the answer, or *unrelated*, using two Yes/No prompts. A rule blocks number swaps.
4. **Answer by label:**
   - *same*: the 4B answers with the fact;
   - *step*: the 12B answers with the fact under a "this may be a step" header;
   - *unrelated*: the 4B answers exactly as if memory were off.

Live, on a third fresh set no phase had seen (phase 28, findings 83–84):

| Set | Memory off | Gate only | Best 4B-only rule | **Local system** |
|---|---|---|---|---|
| Paraphrases (313) | 16.6% | 95.5% | 93.0% | **95.2%** |
| Two-hop (352) | 24.7% | 38.9% | 36.1% | **55.4%** |
| Near-duplicates (129) | 35.7% | 31.8% | 35.7% | **39.5%** |

The two-hop gain held on all three fresh sets: +17 to +19 points over the best 4B-only rule (findings 72, 76, 83). The remaining cost is near-duplicates: a few answers still copy the wrong stored fact (11 copies, 4 broken out of 129).

## What doesn't work

- **Lessons.** Self-written "what I should have done" notes break about two right answers for each one they fix (findings 3, 6–8). Most of that harm is simply a longer prompt: lorem-ipsum filler of the same length does the same damage (finding 14).
- **Weight edits.** Five variants were tried: MEMIT-style, multi-layer, subject-keyed, different clamps, and training on a use question (phases 5, 9, 12, 16, 23).
  - They install the edited answer: 93 / 119.
  - Mostly they unlock what the model half-knew. A placebo edit installs 2 / 119.
  - They transfer to at most 31% of rewordings, and almost never get used as a step (1–4 / 43).
  - They damage unrelated answers in a way no gate can catch.
  The edits behave like a lookup keyed on the question's wording, which is worse than the memory above (findings 18–23, 29–36, 47–49).
- **Confidence gates.** The 4B is as confident when wrong as when right, both for lessons (finding 11) and for choosing between its own answer and the 12B's (finding 79).
- **Blocking the copy at decode time.** Banning the stored answer's first token cuts copies from 8 to 2. But accuracy drops 1.4 points, because the 4B rarely copies on step items and the ban also blocks right answers that share a first token (findings 85–86).

## What's inside the model

- **Where a lesson acts:** a lesson acts in the late layers (27+), where the answer forms. A probe can predict which answers it will break (AUC 0.785), but not better than the model's own confidence (findings 9–10).
- **Copying:** with a logit lens on two-hop step answers, the right answer is in the top 10 at some layer in 60% of the 4B's copies. Then the stored answer wins in the last layers. In composed answers, the bridge entity rarely shows as a top token at the answer position (findings 80–82). Blocking the copy, though, doesn't bring the right answer out (finding 85), so "present inside" was a weak signal.

## The bottom line

In this setting, "learning from mistakes" that holds up is **retrieval plus a good check**. Two pieces did the real work:
- a fixed similarity gate removes the noise of off-topic memory;
- a stronger local model decides whether a remembered fact fits, and answers when it's a step.

Nothing tested here changed what the 4B *knows* in a way it could then use. Weight edits stayed wording-keyed lookups, and the interpretability results explained the failures more than they fixed them.

## Limits

- One small model, in 8-bit, with a 10–15% first-token drift floor under any weight change.
- One task family: single-fact trivia.
- Small near-duplicate sets, where differences of 2–4 items decide predictions.
- The API-built sets inherit their generators' choices, and the builders' checks rejected sources unevenly.

## Directions not yet tried

- LoRA fine-tuning on many rewordings of each fact.
- Activation steering instead of token bans.
- Sparse-autoencoder features.
- Other models: unquantized or another family.
- Non-trivia corrections: code, maths, agent tasks.

## Reproducing

- **Code:** each phase is a script (`phaseNN.py`, the builders `build_*.py`, `local_system.py` for the final pipeline). Run outputs are in `runs/gemma3-4b-*`.
- **API:** the builders need an NVIDIA API key in `.env`, which isn't committed.
- **Long runs:** these were chained with `run_phase25.ps1` / `run_phase28.ps1`. `keep_awake.py` keeps the laptop awake on AC power while they run.
