# reflective_ai — design notes

A running log of design changes, intent, and what's next. Append as we go.

## Current state (2026-05-16)

Pivoting from "chatbot with RAG over its own chat log" to "agent that reflects on its own task failures." The original reflection loop in `scheduler.py` had no grounding signal — it reflected on its own prior reflections. New design follows Reflexion (Shinn et al., 2023) and Voyager (Wang et al., 2023): task → attempt → grade → lesson on failure → retrieve relevant lessons before the next attempt.

The broader research question: **can an LLM, given its own past failures as context, do better than it would cold?** That's the closest functional analog to "learning from mistakes" with current tech. Phenomenal feeling / consciousness is out of scope.

## The plan (6 steps)

1. **Pick a task with verifiable outcomes.** ← done (see Step 1 section below)
2. **Stop polluting memory + restructure schema.** ← done
3. **Add a grader.** ← done (see Step 3 section below)
4. **Failure-triggered reflection.** On a wrong answer, ask the model for a lesson; store it. ← done. v1 prompt produced platitudes; v2 (diagnosis-first, ban-on-platitudes) produced usable lessons on Llama 70B.
5. **Lesson-aware retrieval at attempt time.** ← done. Llama seen-40: 92.5% (memory off) → 97.5% (memory on). Decomposes into 1 real fix, 1 memorization, 1 stubborn wrong (the "lesson can't fix wrong knowledge" case — MS/Apple).
6. **Evaluate on held-out.** ← done. Llama 24-Q held-out: 100% (memory off) → 95.8% (memory on). Memory broke one previously-correct answer (Hoover/Empire State). See RESULTS.md for the full writeup.

---

## Step 1 — Task selection (2026-05-17)

### Why this matters more than it looks

A random trivia set (TriviaQA, HotpotQA, etc.) is wrong for this experiment. If question N fails because of failure mode X, but question M is about something totally unrelated, then a lesson extracted from N's failure ("watch out for X") has nowhere to apply on M. The reflection loop would generate lessons that never get retrieved usefully — and we'd conclude "reflection doesn't help" when really we just chose a non-transferable task.

The fix: group questions by **shared failure mode**. If the agent fails Q1 in a category and writes a lesson, that lesson should plausibly help on Q2–Q5 in the same category. Different categories should NOT share lessons. This gives us a clean signal: improvement within category = reflection working; cross-category bleed = lessons too generic.

### The 40-question set (`questions.csv`)

8 categories × 5 questions. Schema: `question, expected_answer, category`.

| Category | Failure mode it targets |
|----------|------------------------|
| `authorship` | Confusing original creator with adapter/franchise owner |
| `sequencing` | Temporal ordering (which came first) — LLMs are weak at this |
| `near_name` | Two similarly-known people/things; picking the wrong one |
| `units` | Unit context (Celsius vs Fahrenheit, km vs miles) |
| `first_to` | "First X to Y" — specificity of the qualifier matters |
| `negation` | "Which of these is NOT…" — LLMs over-attend to the listed items |
| `counting` | Numeric facts with no easy interpolation |
| `geography` | Capital/largest/longest — well-known confusions (Brazil → Rio not Brasília) |

### What this set is deliberately NOT

- Not random trivia. Each question has 4 siblings sharing a failure mode.
- Not adversarial. The questions are answerable by a strong LLM most of the time. We want *some* failures, not most — too many failures and there's no baseline to improve from.
- Not enormous. 40 is enough to see category-level patterns, small enough to inspect by hand and iterate.

### Known gotchas

- **`units` and `counting` answers are numeric.** The string-match grader will fail on format variation ("100" vs "100°C" vs "100 degrees Celsius"). Plan: when the grader lands in step 3, use an LLM-judge fallback for these categories, or instruct the prompt to reply with bare numerals only.
- **Q27 (RGB primary).** "Yellow" is correct for additive RGB but a strong model might argue from subtractive/RYB. Acceptable — if it gets this wrong, the lesson should be "match the framework named in the question."
- **Geography Q37 has a non-ASCII character** (Brasília). The grader needs to be accent-insensitive.

### What's next

Step 3: grader. Need a `grade(question, answer, expected) -> (correct: bool, feedback: str)` that:
- Strips/lowercases/accent-folds for substring match
- Falls back to LLM-judge for numeric / fuzzy answers
- Updates the corresponding row in `attempts.csv` with `correct` and `expected_answer`
Plus a small driver script that loops over `questions.csv`, calls `agent.answer`, calls the grader, and prints accuracy by category.

---

## Step 2 — Memory schema + prompt fix (2026-05-16)

### Why

The old `memories.csv` mixed three things in one table (user / agent / reflection) keyed only by a `type` column. Two problems:

- The agent's verbose meta-narration (e.g. `**My Past Responses:** ...`) got stored as agent memory and later retrieved into prompts. The model was learning from its own scratchpad.
- "Reflection" rows were free-text blobs not linked to anything. There was nothing to ground reflection against, so reflections were always vague self-narration ("I should be more helpful").

For reflection-on-mistakes to work, the store needs to distinguish **attempts** (what happened, with grading info) from **lessons** (what was learned). Different access patterns: attempts are scored numerically; lessons are retrieved by similarity.

### What changed

- **`memories.csv` → `memories_archive.csv`.** Kept for archeology; not read by new code.
- **New `attempts.csv`.** Columns: `id, timestamp, question, answer, correct, expected_answer, retrieved_lesson_ids, notes`. `correct` and `expected_answer` start empty — the grader (step 3) fills them in.
- **New `lessons.csv`.** Columns: `id, timestamp, text, source_attempt_id`. Empty until step 4 produces lessons.
- **New `lessons.faiss`.** FAISS index persisted to disk. The old code re-embedded the entire CSV on every startup (slow + paid API calls). Now the index is loaded from disk; an alignment check rebuilds it only if it's out of sync with `lessons.csv`.
- **`memory.py`** rewritten around the new schema. Public API: `record_attempt`, `record_lesson`, `retrieve_lessons`. Old `store_memory` / `retrieve_memories` removed.
- **`agent.py`** rewritten. Entry point: `answer(question)`. Prompt explicitly constrains the model to reply with only the answer (no preamble, no reasoning, no meta-narration). Retrieves lessons (currently always empty) and records the attempt.
- **`main.py`** — route renamed `/chat` → `/ask` to match the new framing.
- **`scheduler.py`** deleted. Step 4 will reintroduce reflection on a different trigger (failure, not a 5-turn timer) — the old version doesn't survive.

### Files touched

- `NOTES.md` (new)
- `memory.py` (rewrite)
- `agent.py` (rewrite)
- `main.py` (small)
- `scheduler.py` (deleted)
- `memories.csv` → `memories_archive.csv` (renamed)

### Sanity check

After this step you should be able to:

1. Start the server: `uvicorn main:app --reload`
2. Hit it: `curl "http://localhost:8000/ask/?question=what is the capital of france"`
3. See a new row in `attempts.csv` with empty `correct` / `expected_answer` / `retrieved_lesson_ids`
4. Confirm `lessons.csv` is empty and `lessons.faiss` exists (created on first import of `memory`)
5. Crucially: the `answer` column should be **just the answer** (e.g. "Paris"), not a multi-paragraph monologue

If step 5 fails — model still generates preamble — tighten the prompt in `agent.py:build_prompt`.

### Known gotcha for step 3

`attempts.csv`'s `correct` column will round-trip as the strings `"True"` / `"False"` through pandas, not booleans. When the grader lands, either store as `1` / `0` from the start or parse explicitly on read. Easy to fix; flagging it now so future-you doesn't get a silent bug.

### What's next

Step 3: write the grader. Needs a question set first — pick or create one (30–50 trivia Q&A pairs is plenty). Once that exists, the grader is ~10 lines: string-match for trivia, LLM-judge for fuzzier answers.

---

## Step 3 — Grader + evaluation driver (2026-05-17)

### Why two-tier grading

The grader has to survive three kinds of model output:

1. **Clean direct answer** ("Paris") — normalized substring match works fine.
2. **Format variance** ("100°C" vs "100" vs "one hundred degrees") — substring match catches the easy case; LLM judge catches the rest.
3. **Verbose wrong answers that echo the expected token** — e.g. "Microsoft, founded in 1975, predates Apple by one year." For sequencing/near-name/negation categories, the expected answer is *literally inside the question* as one of the offered options. A naive substring match would mark "the answer contains the word 'Apple'" as correct.

The rule used by `grader.grade`:

> If the expected answer appears in the question text (= it's one of the multiple options being asked about), skip string-match and go straight to LLM judge. Otherwise, try string-match first; on miss, fall back to LLM judge.

This keeps grading deterministic on ~half the questions (authorship, units, first_to, counting, geography) and only uses the non-deterministic judge where it actually needs to (sequencing, near_name, negation, plus any format-mismatch fallthrough).

### What changed

- **`grader.py` (new)** — `grade(question, answer, expected) -> (correct, note)`. The `note` is either `"string_match"` or `"llm_judge"` and gets written into the attempt row's `notes` column, so you can audit which grading path was used for each item.
- **`evaluate.py` (new)** — the driver. Loops `questions.csv`, calls `agent.answer`, grades, records the outcome, prints per-category accuracy at the end. Supports `--limit N` for smoke tests.
- **`memory.py`** — added `record_attempt_outcome(attempt_id, correct, expected_answer, notes=None)`. Critical detail: `correct` is stored as int `1`/`0`, **not** Python bool. This resolves the gotcha flagged in step 2 (booleans round-trip as strings `"True"`/`"False"` through CSV and break truthiness checks on reload).
- **`agent.py`** — `answer(question)` now returns `(reply, attempt_id)` so the eval driver can write the outcome back to the correct row.
- **`main.py`** — unpacks the tuple; the HTTP route still returns just the reply.

### Files touched
- `grader.py` (new)
- `evaluate.py` (new)
- `memory.py` (added function)
- `agent.py` (signature change: returns tuple)
- `main.py` (unpack)

### How to run

```powershell
.\venv\Scripts\Activate.ps1
python evaluate.py --limit 5     # smoke test, ~5 questions
python evaluate.py               # full 40-question run
```

After a full run, inspect `attempts.csv`:
- `correct` is `1` or `0` for every row
- `notes` shows which grader path (`string_match` or `llm_judge`) graded it
- Sort by `category` and eyeball the failures — those are the seeds for step 4's lessons

### What to read into the baseline

This run is the **memory-off baseline**: `lessons.csv` is still empty, the agent has nothing to retrieve, the lesson block in the prompt is absent. Whatever accuracy you see is the model's raw capability without reflection.

Expected pattern (informed guess, will be wrong in interesting ways):
- High on `authorship`, `geography`, `first_to`
- Mid on `units`, `counting` (numeric format may cost some)
- Lower on `sequencing`, `near_name`, `negation` — the categories the set deliberately targets

**Write the per-category numbers down before step 4.** They're the control condition for the whole experiment. Without them, "did reflection help?" isn't answerable.

### Known limits

- **Model name is now env-driven.** All Gemini calls go through `gemini_client.py`, which reads `GEMINI_MODEL` from env (default `gemini-2.5-flash`). Reason: `gemini-2.0-flash` was moved off Google's free tier (`limit: 0` quota errors). When the current default ages out too, swap via `.env` instead of editing source. Try `gemini-flash-latest` as an alias if specific versions stop working.

### Addendum (2026-05-17): rate limits + a ground-truth bug

**Two issues surfaced on the first attempted full run.**

**(a) Test-set bug — caught by the agent.**
Sequencing question 1 had expected answer `"Apple"` for *"Which was founded first, Microsoft or Apple?"* Microsoft (1975) is actually older than Apple (1976). The model answered "Microsoft" — correctly — and the grader marked it wrong against bad ground truth.

This is the kind of failure that matters disproportionately in a reflection-based system: if it had slipped past, step 4 would have extracted a lesson ("Apple was founded before Microsoft") and step 5 would have *poisoned* retrieval on future related questions. Bad test data makes the agent actively worse over time. Spot-check expected answers; don't trust your own ground truth without verification. The other 39 questions were audited and look correct.

Fix: `questions.csv` row patched to `"Microsoft"`.

**(b) Free-tier `gemini-2.5-flash` is 5 RPM.**
At ~1–2 API calls per question (answer + LLM-judge when needed), the eval triggers the cap by question 6–7. Two changes:

- **`gemini_client.py` (new).** Single wrapper around `genai.generate_content` and `genai.embed_content`. Catches `ResourceExhausted`, sleeps 30s / 60s / 90s on successive failures, then surfaces the error if still blocked. `agent.py`, `grader.py`, `memory.py` all route through it now — no more duplicated `genai.configure` / model-string boilerplate.
- **`evaluate.py` throttles between questions.** `EVAL_THROTTLE_SECS` env var, default 20s. With ~2 calls/question this keeps us comfortably under 5 RPM. Set to `0` if you upgrade to paid tier.
- **`evaluate.py --reset` flag.** Wipes `attempts.csv` before running. Needed for clean baseline runs — without it, repeated runs append duplicates and confuse per-category stats.

### Estimated full-run time on free tier

- 40 questions × 20s throttle ≈ 13 min
- Plus retry sleeps if a rate-limit miss happens anyway
- If this is too slow once step 4 doubles the API call count, swap to `gemini-2.5-flash-lite` (typically higher RPM on free tier) or enable billing on the GCP project.

### Addendum 2 (2026-05-17): moved generation off Gemini

Gemini free tier turned out to be unusable: not just 5 RPM but a **daily cap of 20 `generate_content` requests** per model (`GenerateRequestsPerDayPerProjectPerModel`). At ~2 calls/question we can't finish even one 40-question run. Throttle/retry can't help — a daily cap resets in 24h, not seconds. (Partial baseline before hitting the wall: 14/14 correct across authorship + sequencing + near_name.)

**Generation now goes through an OpenAI-compatible endpoint (`llm_client.py`), defaulting to NVIDIA NIM.** Both NVIDIA and Ollama speak the OpenAI protocol, so switching providers is purely an `.env` change — no code edits.

- **`gemini_client.py` → `llm_client.py`.** `generate()` now uses the `openai` SDK against `LLM_BASE_URL`. Returns the text string directly (callers updated: `generate(prompt).strip()`, no more `.text`). `temperature=0` for reproducibility. Retry catches `openai.RateLimitError`.
- **Embeddings stayed on Gemini.** They're low-volume (only when lessons exist) and use a *separate* quota from generation, so they don't hit the daily generate cap. `embed()` still calls Gemini, retry catches `ResourceExhausted`. `EMBED_DIM` unchanged at 768. Migrate to NVIDIA embeddings later only if Gemini's embed quota becomes a problem.
- **`EVAL_THROTTLE_SECS` default → 0.** NVIDIA's 40 RPM is plenty; retry covers the rare burst.

**Required `.env` settings** (generation provider):

```
# NVIDIA (default)
LLM_BASE_URL=https://integrate.api.nvidia.com/v1
LLM_MODEL=microsoft/phi-4-multimodal-instruct
LLM_API_KEY=nvapi-...          # from build.nvidia.com  <-- the one thing you MUST set

# --- or Ollama fallback (offline / reproducible) ---
# LLM_BASE_URL=http://localhost:11434/v1
# LLM_MODEL=llama3.1:8b
# LLM_API_KEY=ollama           # ignored by Ollama but must be non-empty

# still needed for embeddings:
GOOGLE_API_KEY=...
```

`LLM_BASE_URL` and `LLM_MODEL` now default to NVIDIA + Phi-4 in `llm_client.py`, so in practice only `LLM_API_KEY` and `GOOGLE_API_KEY` must be present in `.env`.

### Model selection (2026-05-17)

Spent several rounds picking a generation model. The decision rule, in priority order:

1. **No reasoning models.** A model that thinks before answering (MiniMax M2, DeepSeek-R1, QwQ, Seed-OSS with thinking on) confounds the experiment: chain-of-thought is itself a mechanism that fixes the reasoning/instruction traps we're testing, so we couldn't attribute any accuracy gain to *memory* vs. the model's own reasoning. The whole experiment is "does reflection-from-memory help?" — a second improvement mechanism in the room makes that unanswerable.
   - *MiniMax M2*: rejected — thinking is baked in, can't disable cleanly; vendor recommends against it.
   - *Seed-OSS 36B*: usable in principle (`thinking_budget: 0` disables thinking) but no advantage over a plain instruct model, and 36B risks acing the set.
2. **Plain instruct, `temperature=0`.** Reproducibility — we're measuring small before/after deltas; sampling noise would swamp them.
3. **Capable enough to know the facts, weak enough to make instruction/disambiguation slips.** We want failures that a *lesson* can fix (misreading "NOT", grabbing the wrong near-name option), not pure knowledge gaps (memorizing a fact doesn't generalize to its category siblings).

**Chosen: `microsoft/phi-4-multimodal-instruct`.** Non-reasoning, ~14B, knows most facts → failures should concentrate on the lesson-correctable traps. Weaker than the Gemini 2.5 Flash that went 14/14, so we should actually see failures.

**Fallback if Phi-4 aces it (>90%): `nvidia/nemotron-mini-4b-instruct`** (one `.env` line change). 4B guarantees more failures; downside is some will be knowledge gaps rather than reasoning slips.

### Signal concern to revisit

Partial Gemini run hit 14/14 before the cap. If the full Phi-4 run comes back >90% overall, the set is too easy and step 4 has too few failures to learn from. Two levers: switch to Nemotron-4B (more failures), or harden the set (trickier sequencing/negation, adversarial near-name pairs). Reflection on 2–3 failures won't show a measurable effect — we need a meaningful failure count before step 4 is worth building.

### Addendum 3 (2026-05-17): the LLM judge was unreliable — replaced with a deterministic grader

First full Phi-4 run reported **95%**. It was wrong. The LLM judge (Phi-4 grading its own answers) produced **false positives**: it marked "Apple" correct when the expected answer was "Microsoft", "electric light bulb" correct vs "telephone", and "DRC" correct vs "Algeria". Verified directly — the judge literally returns `"Yes"` to *"does 'Apple' convey the same factual content as 'Microsoft'?"*

**Root cause:** a model is not a reliable judge of ground truth it doesn't itself know. Asking a weak model "are these the same?" against facts it's shaky on yields rubber-stamping. This is a general methodology trap — don't use an LLM judge for factual correctness unless the judge is clearly stronger than the model under test, and even then, prefer deterministic checks.

**Fix:** `grader.py` is now fully deterministic, no API calls:
- Expected answer numeric → parse both sides, compare. Integers exact; decimals get ±0.05 slack (handles "42.195" vs "42.2"). This correctly fails the paper-ignition answer (model gave 451°F, question asked Celsius/233).
- Expected answer non-numeric → normalized string containment (accent-folded, punctuation-stripped). Every false positive above is fixed because the wrong answer doesn't *contain* the expected token ("Apple" ⊅ "Microsoft").

**Residual risk (noted, low):** containment can false-positive if the model gives a verbose answer that names the expected option while asserting the wrong one ("Apple, not Microsoft, came first"). The answer-only prompt constraint keeps answers short enough that this didn't occur. Revisit if a future model gets chatty.

Bonus: grading is now reproducible and free, so step 5's before/after comparison won't have judge noise in it.

## Baseline results — Phi-4, memory OFF (2026-05-17)

**Overall: 85% (34/40).** Saved to `results_baseline.csv`. This is the control condition.

| Category   | Accuracy | Notes |
|------------|----------|-------|
| authorship | 100% | |
| near_name  | 100% | |
| negation   | 100% | |
| first_to   | 100% | |
| units      | 80%  | gave 451°F when Celsius was asked |
| counting   | 80%  | "M" states: said 4 (it's 8) |
| geography  | 80%  | largest African country: said DRC (it's Algeria) |
| sequencing | **40%** | Microsoft/Apple, telephone/bulb, Eiffel/Statue all wrong |

**The 6 failures, classified by whether a lesson could transfer:**

- **Transferable (shared failure mode → the interesting cases):**
  - *sequencing* (3 failures): the model systematically misjudges temporal order. A lesson like "for founding/invention-order questions, recall the actual years instead of trusting which is more iconic" could plausibly help all 5 sequencing questions, including the 2 it currently gets right.
  - *units* (1 failure): answered in the wrong unit. A lesson "answer in the exact unit the question requests" could generalize across units questions.
- **Isolated (fact-specific → a lesson is just memorizing the answer, won't generalize):**
  - *counting* (M states), *geography* (largest African country).

**Verdict: keep Phi-4, proceed to step 4.** The failure profile is close to ideal — `sequencing` gives a concentrated, shared, plausibly-transferable failure mode, which is exactly what's needed to test "do reflection lessons generalize?" More failures from a weaker model (Nemotron-4B) would mostly be isolated knowledge gaps, which are *worse* for the experiment, not better. The real test in step 5 will be whether the reflection step (step 4) produces lessons abstract enough to transfer across sequencing questions, rather than memorizing individual founding dates.
- **LLM judge is non-deterministic.** Re-running can flip 1–2 borderline calls. For step 6's eval, run each condition 2–3 times and average — don't read into single-run deltas of <5%.

### What's next

Step 4: failure-triggered reflection. When `grade(...)` returns `correct=False`, hand the (question, model_answer, expected_answer) triple to the model and ask: *"In one sentence, what general lesson would prevent this mistake in the future?"* Store via `record_lesson` with `source_attempt_id` linking back. Do NOT enable lesson retrieval during this pass — we want to accumulate lessons from a clean baseline pass first. Step 5 turns retrieval on and re-runs.

## Step 4 — failure-triggered reflection (2026-05-17)

`reflect.py` reads failures (`correct == 0`) from `attempts.csv`, asks the model to write a transferable lesson for each, stores via `memory.record_lesson`. Retrieval stays off (that's step 5). `memory.reset_lessons()` lets us wipe + regenerate while tuning. Also moved embeddings local this step — see Addendum 4.

### v1 result: naive prompting produces vacuous lessons

Prompt asked for "one general lesson... a transferable principle, not this specific fact." All 6 lessons came back as interchangeable platitudes:

- "Always cross-reference your facts with multiple reliable sources before providing an answer."  (×4, near-verbatim)
- "Always double-check your answers... use a calculator to convert units."
- "Always double-check your answers against reliable sources."

**Why this happens (the finding, not a bug):**
1. The model never diagnoses *why* it failed — it pattern-matches "I was wrong" → generic "be careful," instead of naming the failure mode (temporal order, unit conversion, counting).
2. The advice isn't self-applicable: "cross-reference reliable sources" / "use a calculator" — it has neither at inference. It's parroting human advice that doesn't apply to a frozen model.
3. Lessons are near-identical → embed to ~the same vector → retrieval can't discriminate. Running step 5 on these would show no effect (or mild noise).

**Deeper split these failures expose** (matters for the thesis):
- *Process errors* (units: knew 451°F, didn't convert to the requested Celsius) — fixable by a good lesson.
- *Knowledge errors* (believes Apple predates Microsoft; bulb before telephone) — NOT fixable by a general lesson. If the recalled fact is wrong, "check the dates" changes nothing; the only fix is memorizing the specific answer (lookup-table trap, doesn't generalize). Sequencing may be unfixable-in-principle by reflection.

### v2 result: diagnosis-first prompt — rescued the process errors, not the knowledge errors

v2 prompt forces (a) name the specific error type, (b) give a rule usable with only the model's own reasoning (no tools/sources), (c) explicit ban on "double-check / be careful / consult sources". Regenerated lessons split cleanly into two tiers:

**Tier 1 — sharp, transferable, self-applicable (process errors):**
- *units* (#4): "Confusing Fahrenheit with Celsius → always convert to the unit the question asks for." Ideal — diagnostic, generalizes across units questions, no tools needed.
- *sequencing* (#2, #3): "Confused which came earlier → compare the actual years directly, without assuming order based on fame/general knowledge." Correct meta-strategy, a principle not a fact.

**Tier 2 — still weak (isolated-knowledge errors):**
- Microsoft/Apple (#1): right diagnosis but rule still leaked "cross-reference with a reliable source" despite the ban.
- counting (#5): "make a mnemonic / visual aid" — not executable at inference.
- geography (#6): rambling, near-incoherent.

**Conclusion:** prompt design matters a lot (v1 → v2 was a big jump), but it can't manufacture a transferable principle where none exists. Process errors yield good lessons; isolated-knowledge errors don't. This is the experiment's core result taking shape.

Lessons are now content-differentiated (years / units / counting / countries), so their embeddings differ and retrieval can discriminate — unlike v1's interchangeable platitudes. Good enough to proceed to step 5.

### Caveat for step 5/6 design — memorization vs transfer

Re-running the *same* 40 questions conflates two very different things:
- **(a)** Does the lesson fix the exact question it came from? Weak test — for a same-question re-run, the most-similar retrieved lesson IS the one generated from that question, so a "fix" is closer to memorization.
- **(b)** Does a lesson transfer to *sibling* questions it did NOT come from? Strong test — real generalization.

Step 5 (re-run same 40, memory on) measures mostly (a) plus some within-category (b). Step 6 must add **held-out questions** (new items per category, never seen, no lesson generated from them) to isolate (b). Without held-out, a big step-5 jump could just be the lookup-table trap. Plan held-out questions before declaring success.

### Addendum 4 (2026-05-17): embeddings moved local

`models/embedding-001` got 404'd — Google deprecated it (second Gemini model to die mid-project, after `gemini-2.0-flash`). Rather than chase another Gemini embedding ID that may also vanish, embeddings are now a **local sentence-transformers model** (`all-MiniLM-L6-v2`, 384-dim, CPU). No API, no rate limits, no deprecation, fully reproducible. `EMBED_DIM` changed 768 → 384 (free — lessons were empty). This removes Gemini from the project entirely; `GEMINI_API_KEY` in `.env` is now unused.

## Step 5 — memory-aware retrieval on Llama (2026-05-24)

Wiped phi-4 lessons, switched default model to `meta/llama-3.3-70b-instruct` (phi-4-multimodal got "DEGRADED" twice on NVIDIA in one session). Re-ran baseline and reflection on Llama, then memory-on eval on the same training set.

**Llama 3.3 70B baseline (memory off):** 92.5% (37/40). Stronger than Phi-4 (85%) — fixed the M-states counting error, the DRC/Algeria geography error, and the Eiffel/Statue sequencing error. The 3 remaining failures:
- sequencing: Microsoft/Apple → "Apple" (wrong)
- sequencing: telephone/bulb → "electric light bulb" (wrong)
- units: paper ignites → "233.9" (close to 233 but our integer grader rounds to 234)

**Llama reflection lessons (v2 prompt):**
1. MS/Apple → "When comparing the founding dates of two companies, always recall or deduce the founding year of each company and compare the years directly, rather than relying on general knowledge or assumptions about which company is older."
2. telephone/bulb → "When comparing the timeline of inventions, create a mental or written timeline of major events and their corresponding years to ensure the correct order of occurrence."
3. paper ignite → "When providing a numerical value in response to a question that references a specific, well-known value (such as the title of a book), round the answer to the nearest whole number..."

Notably sharper than phi-4's lessons (which leaked "consult reliable sources" platitudes even with v2). Llama follows the diagnosis-first format.

**Llama memory-on (training set):** 97.5% (39/40). Two fixes:
- telephone/bulb FLIPPED to correct — *real lesson-driven fix*. Llama's year-recall is correct (1876/1879); lesson gave it the strategy.
- paper ignite FLIPPED to "233" — *memorization fix*. Lesson came from this exact question; retrieved for this exact question. Headline +1 but lookup-table-shaped.
- MS/Apple STILL wrong. Llama followed the lesson (recall years, compare), but its recall is wrong (believes Apple is older than Microsoft). **A sharp meta-strategy lesson cannot fix a knowledge error.** The most important data point of the experiment.

## Step 6 — held-out (2026-05-24)

Drafted `questions_holdout.csv` (24 Q, 3 per category) — each held-out question factually distinct from its training siblings but sharing the category's failure mode. Added `--questions` and `--no-memory` flags to `evaluate.py` plus `use_memory` plumbing in `agent.py` so we can run any question set in either condition without wiping lessons.

**Held-out memory OFF: 100% (24/24).** Llama got every held-out question right. None of the questions designed to target the failure modes (sequencing, units, etc.) actually tripped Llama. **Implication: failures don't cluster by category-level reasoning weakness in a strong model — they're idiosyncratic factual blind spots.** The MS/Apple miss isn't a sequencing-failure-mode; it's a specific belief.

**Held-out memory ON: 95.8% (23/24).** One previously-correct answer FLIPPED to wrong: Hoover Dam vs Empire State Building. Memory-off said Empire State (correct, 1931 < Hoover 1936); memory-on said Hoover Dam.

The mechanism is the mirror of MS/Apple: the retrieved "compare actual years" lesson prompted Llama to recall years for both, but its recall was wrong on this pair, and structured reasoning over wrong recall produced a wrong answer where gut intuition produced a right one. **Lesson + wrong recall can hurt as well as fail to help.**

See `RESULTS.md` for the consolidated writeup.

## Phase 2 setup — local Gemma 3 4B for harm measurement + interpretability (2026-11-15)

Plan: (1) re-run the pipeline on a weaker local model and count **harms** (correct → wrong under memory) alongside fixes; (2) inspect activations on the fix/harm pairs (logit lens, patching, then a probe that predicts harm before the lesson is applied). Weight-space edits (MEMIT etc.) parked until after.

- **Why local:** the NVIDIA API returns text only — no activations. Interpretability needs the model in-process.
- **Model: `google/gemma-3-4b-it`**, already in the HF cache. Chosen over Ollama's `gemma4:e2b` because Ollama can't expose activations, and the harm cases must come from the same model we inspect. Gemma Scope SAEs should exist for Gemma 3 (verify before relying on them).
- **8-bit (bitsandbytes):** bf16 weights are ~8.6GB; the RTX 4060 has 8GB. 8-bit uses 5.1GB. Activations shift slightly vs full precision — fine for logit lens/probes, a small mismatch for off-the-shelf SAEs.
- **`llm_client.py`:** `LLM_BACKEND=local` switches `generate()` to the in-process model (greedy decoding, equivalent to temp 0). `load_local()` is public so interpretability code reuses the same instance. API path unchanged and still the default.
- **venv:** torch swapped to the CUDA build (`2.12.0+cu130`), plus `bitsandbytes`, `accelerate`.
- **Smoke test:** loads in ~26s, ~3–4s per answer. Already got telephone vs bulb wrong ("The electric light bulb") — good sign this model will fail enough to measure.

## Phase 2, run 1 — Gemma 3 4B fixed/broke measurement (2026-11-16)

`python run_cycle.py --name gemma3-4b --backend local` → everything in `runs/gemma3-4b/` (log in `runs/gemma3-4b.log`). New tools: `evaluate.py --out` (snapshot each run), `compare.py` (paired off→on outcomes + harm rate), `run_cycle.py` (full cycle into its own dir, lessons kept out of the repo root).

**Grader bug found and fixed:** `_parse_number` only read digits, so Gemma's "Nine" (justices) and "Six" (Apollo landings) were graded wrong. Added number words zero–twenty. Re-graded all saved files: Phi/Llama results unchanged (those models answered in digits); Gemma held-out off 19 → 21, on 19 → 20. **The bug was hiding the one harm case** — before the fix the held-out looked like a flat 79.2% → 79.2%.

| Set | Memory OFF | Memory ON | Fixed | Broke | Harm rate |
|---|---|---|---|---|---|
| Training (40) | 85.0% (34) | 87.5% (35) | 1 | 0 | 0% |
| Held-out (24) | 87.5% (21) | 83.3% (20) | 0 | 1 | 4.8% |

- **The only training fix is memorization.** RGB "NOT a primary color": lesson 5 was written from this exact question and retrieved for it.
- **The held-out harm is a different mechanism from Llama's.** Apollo landings: off "Six" (correct) → on "11". Retrieved lessons 4;2;1 — lesson 4 is the *Moon-distance* lesson ("convert to a more familiar scale before calculating"), pulled in by surface similarity ("Moon"), not relevance. Llama's harm (Hoover Dam) was a relevant lesson exercising wrong recall; this one is an **irrelevant lesson retrieved on a keyword** that derailed a correct answer. "11" is plausibly "Apollo 11" leaking in as the salient number — a concrete target for the interpretability step.
- **Lesson quality is weak.** 3/6 lessons are near-platitudes ("mentally verify the order of magnitude", "group into smaller chunks"); lesson 4 is self-contradictory ("convert to kilometers … even if already in kilometers").
- **N is too small for probes.** 1 fix + 1 harm across 64 questions. The interpretability step needs dozens of each → the question set has to grow substantially (hundreds) before training a harm probe.

## Phase 2, run 2 — Gemma 3 4B on 500 TriviaQA questions (2026-11-16)

64 questions gave 1 fix + 1 harm — too few. `build_triviaqa.py` samples 250 train + 250 held-out (seed 0) from TriviaQA rc.nocontext validation; `expected_answer` = aliases joined by "|". Grader now accepts any alias and matches whole words (re-graded all earlier files: no changes). Run: `runs/gemma3-4b-trivia/` (logs `.log` + `.resume.log` — first attempt was killed for low system RAM after step 2; resumed with `run_cycle.py --from-step 3`).

| Set | Memory OFF | Memory ON | Fixed | Broke | Harm rate |
|---|---|---|---|---|---|
| Training (250) | 48.4% (121) | 44.8% (112) | 9 | 18 | 14.9% |
| Held-out (250) | 52.8% (132) | 48.8% (122) | 11 | 21 | 15.9% |

129 lessons written (one per training failure).

- **Memory is net harmful at scale.** It breaks ~2× as many answers as it fixes, on both splits. Per split the sign test is p≈0.11–0.12; pooled (39 broke vs 20 fixed) p=0.018.
- **Even training doesn't benefit,** though every failed training question has its own lesson in the store. Only 9/129 fixed. Lessons are rules, not facts, so a lesson from a question can't supply that question's missing answer — the Llama finding again, now at N=250.
- **Harm isn't copying.** 0/39 broken answers appear verbatim in the retrieved lessons. The broken answers swap to a *different plausible entity* (Maastricht → Lisbon, Wellington → Buenos Aires, Chess → Go, Tin → Indium, George III → George IV).
- **Mechanism (hypothesis): topic-matched heuristics override correct recall.** Maastricht→Lisbon and Wellington→Buenos Aires both retrieved lessons 64;43;7 — geography heuristics like "prioritize the most immediately obvious and widely known neighboring country". Retrieval matches on topic, not on whether the question has the failure the lesson was written for, and the heuristic then steers the model off an answer it had right. Same family as the 64-question Apollo case.
- **Grader noise exists but doesn't flip the sign.** Spot check of the 59 changed pairs: a few are alias artifacts (e.g. "DLS (Duckworth-Lewis-Stern)" → "The DLS method" counted as broke; "Sir Walter Scott" → "Scott"; Gregorovitch "fixed" via a loose Harry Potter alias). Roughly 4–6 per side; the broke > fixed gap survives.
- **Interpretability now has data:** 39 broke / 20 fixed / 214 stayed-right / 227 stayed-wrong pairs in `*_pairs.csv`. Enough for logit lens + patching on the broke cases and a cross-validated broke-vs-stayed_right probe; thin for anything fancier.

## Phase 2, interpretability — harm probe + logit lens (2026-11-16)

`interp_capture.py` → `runs/gemma3-4b-trivia/activations.npz` (500 pairs × 34 layers, residual stream at the answer position, memory-off and memory-on prompts) + per-layer logit lens. `interp_analyze.py` → `analysis.txt`, `probe_auc_by_layer.csv`.

- **Capture gotchas.** (a) First capture stored float16 → 90 infs: Gemma has a massive-activation channel (dim 443, layers 28–32, values > 65504). Re-captured in float32. (b) The pooled out-of-fold AUC understated cross-validated scores (different fold models scale differently); switched to per-fold AUC. (c) Logit lens checked: top-layer lens reproduces the real logits exactly (error 0.000).

**Harm probe** (253 questions right with memory off, 39 broken by memory; features = memory-OFF residual stream, i.e. before any lesson is seen):

| Predictor | AUC |
|---|---|
| Model's own confidence (prob of its answer's first token), no fitting | **0.811** |
| Lesson similarity (max cosine question↔retrieved lessons) | 0.556 |
| Linear probe, best layer (22), 5-fold × 3 CV | 0.785 |
| Permutation null for best-layer AUC (20 shuffles) | mean 0.624, max 0.688 |
| Probe L22 + confidence + similarity | 0.787 |

- **The activations do encode "memory will break this"** — the probe clears the permutation null comfortably, and the signal builds with depth (≈0.55–0.65 through layer 16, ≈0.72–0.79 from layer 18 on).
- **But it's the confidence signal.** The probe doesn't beat the model's own output probability, and adding it on top of confidence gives nothing. At this N, harm prediction doesn't need interpretability.
- **Topic-match strength doesn't predict harm** (similarity AUC 0.556 ≈ chance). The "topic-matched heuristic" story survives qualitatively (broken answers swap to related entities) but *how* similar the lesson is doesn't matter.
- **Broken answers are the model's shaky knowledge:** median confidence broke 0.92 vs stayed-right 1.00.

**Logit lens** (mean logit(OFF answer) − logit(ON answer) at the answer position):
- **Broke (n=34):** with and without the lesson the curves are identical through layer ~18; the gap opens at 21 (+0.26), grows through 27 (+1.46), 30 (+2.79), and is +9.5 at the output. Without the lesson the correct answer only takes the lead between layers 27 and 30 — **the right answer forms late, and the lesson acts in those same late layers** where the answer is being assembled, not in early reading of the question.
- **Fixed (n=13):** same late-layer timing, opposite sign. Lessons act at the same depth whether they help or hurt.
- Caveats: first answer token only; 8-bit model; small n for fixed.

**Confidence gate, simulated** from the existing off/on answers (use lessons only if memory-off confidence < τ; τ picked on train, applied to held-out): **the best τ on train is "never use lessons"** — 48.4% train / 52.8% held-out, identical to memory off. No threshold recovers the fixes without the harms, because fixed cases are about as confident as broken ones (median 0.876 vs 0.92). Confidence separates *broke vs stayed-right* well, but not *fixed vs broke*.

**Bottom line for this phase:** on factual QA, Reflexion-style lessons are net harmful (~2:1 broke:fixed); harm lands on answers the model holds with less than full confidence; it's applied in the late layers where the answer forms; and no confidence gate makes memory net-positive. The lessons themselves have no recoverable value here — the fix has to change *what* is stored (facts / two-track), not *when* it's retrieved.

## Phase 3 setup — two-track memory (2026-11-17)

Design + predictions pre-registered in RESULTS.md ("Phase 3 design") before any run.

- **Code.** `memory.py` gains a correction track (`record_correction` / `retrieve_corrections`, own CSV + FAISS, indexed by the *question*). `agent.py` takes `memory_mode` = lessons | corrections | both; with no corrections the prompt is byte-identical to phase 2 (checked against `git show HEAD:agent.py`). `reflect.py` records a correction per failure (no model call); `--corrections-only` keeps existing lessons. `evaluate.py --memory-mode`. Runner: `run_twotrack.py` (skips any eval whose output exists → resumable).
- **Phase 2 lessons saw the whole alias list.** `reflect.py` passed `expected_answer` straight into the reflection prompt, which for TriviaQA is "Gorbacev|Gorbachav|…". Now uses the canonical answer. Phase 3 reuses the phase 2 lessons unchanged so the lessons arm stays identical; noted as a phase 2 caveat.
- **Canonical answer first.** `build_triviaqa.py` now puts TriviaQA's `value` first, then sorted aliases. Rebuilt files: same questions, same alias sets (verified), only order changed.
- **Determinism check.** Re-ran 40 memory-off training questions in a fresh process: 40/40 answers identical to phase 2. So 8-bit greedy is reproducible here and phase 2's off/lessons runs are reused, not re-run.
- **Paraphrase set** (`build_paraphrases.py` → `questions_trivia_paraphrase.csv`, 236 of 250). Model availability on NVIDIA, 2026-11-17:
  - `meta/llama-3.3-70b-instruct`: **410 Gone — end of life 2026-08-26.** Phase 1 can't be re-run on this endpoint any more.
  - `mistralai/mistral-large-4-1t-a52b`: empty content, then timeouts.
  - `nvidia/nemotron-3-ultra-550b-a55b`: works but added answer hints (quoted "Arma virumque cano" into the Virgil question).
  - **`nvidia/nemotron-3.5-super-vl-120b-a12b`: used.** Fast, clean, different family from Gemma.
  - 14 rejected after 3 tries because the paraphrase contained an accepted alias — mostly questions that name the answer themselves ("Olea europaea" → olive). Median string similarity to source 0.60; 3 near-copies (> 0.9).
- **Git:** `activations.npz` (165MB) blocked the push (GitHub's 100MB limit). Removed from the two unpushed commits with plumbing (backup branch `backup/before-npz-removal`), `*.npz` added to `.gitignore`. Regenerate with `interp_capture.py`.

## Phase 3 run — two-track results (2026-11-17)

`run_twotrack.py --source runs/gemma3-4b-trivia --name gemma3-4b-twotrack`. The first launch was killed for low memory during train/corrections, after the 129 corrections were built. A re-run of the same command resumed and finished the remaining 8 evals (about 1h40 total). Log: `runs/gemma3-4b-twotrack.resume.log`.

- **Headline:** corrections fix 126/129 training and 106/119 paraphrase failures. Held-out: corrections 14 fixed / 15 broke, lessons 11 / 21, both 17 / 21. All 4 pre-registered predictions hold in direction (table in RESULTS.md).
- **compare.py bug, fixed:** phase 2 off runs have no `retrieved_correction_ids` column, so the merge didn't suffix it and the pairs CSVs silently dropped correction ids. Now `retrieved_*` columns are always taken from the on run. Pairs CSVs regenerated; counts unchanged.
- **Everything that fixed something was a copy.** Train: 126/126 fixes equal the stored correct answer. Paraphrase: 102/106. Own correction retrieved at rank 1 for 100% of train and paraphrase (min cosine 0.763, median 0.945). So the paraphrase set tested MiniLM's robustness to rewording, not the model. My pre-registered framing overclaimed what this set could show.
- **Held-out changes are noise on fragile answers.** 0 of 29 changed answers (fixed or broke) copy a retrieved correction. 17 of 33 broken held-out answers break in at least 2 arms. Broken answers have lower memory-off confidence (from `activations.npz` `conf_off`; median 0.92–0.97 vs 1.00, MWU p < 1e-4) in every arm. Same pattern on train (10 broke under corrections, all questions with no correction of their own).
- **Similarity gate, simulated (post hoc):** top-1 cosine to a stored question is ≥ 0.763 when the own correction exists and ≤ 0.641 on held-out. Gate at 0.7 gives train 98.8%, paraphrase 93.2%, held-out 52.8% (= off), with 0 broke anywhere. Exact rather than estimated, because a gated-out prompt is byte-identical to memory-off and greedy decoding is deterministic. One train question gated in via a neighbour (0.76) and didn't break. Needs a fresh split to confirm.
- **Unfixed:** train 3 (2 grader artifacts: "Thetis" vs "(HMS) Thetis", the 9-country list). Paraphrase 13, including grader artifacts ("GM", "tonycurtis") and paraphrases that changed the question ("currently serves as Taoiseach" lost its date, so "Simon Harris" is arguably right).
- Analysis script was ad hoc (scratchpad, not committed); its numbers are reproducible from the pairs CSVs + `corrections.csv` + `activations.npz`.

## Phase 4 setup — gate replication + placebo (2026-11-17)

Design + predictions pre-registered in RESULTS.md ("Phase 4 design") before any run.

- **Gate** (`agent.py`, `--gate` / `CORRECTION_GATE`): if the top-1 correction's cosine similarity is < 0.7, drop all corrections, so the prompt is byte-identical to memory-off. Otherwise use the usual top-3. That's the exact rule simulated in phase 3, not a per-correction filter. `retrieve_corrections` now returns `sim` = 1 − d/2 (MiniLM vectors are unit-length; checked, and the held-out max of 0.641 matches the phase 3 analysis).
- **Placebos** (`memory_mode`): `placebo_lorem` puts "Notes:" + lorem ipsum in the corrections slot, cut at a word to the length of that question's real corrections block (within 12 chars). `placebo_random` puts in 3 corrections drawn at random, seeded by crc32 of the question.
- **Prompt checks** on 40 questions against `git show HEAD:agent.py`: off, ungated corrections and both are byte-identical to phase 3. Gated equals off below 0.7 and ungated at or above it. Lorem length matches. Random is reproducible.
- **Fresh split:** `build_triviaqa.py --seed 1 --exclude <phase 2/3 files>` writes `questions_trivia_v2.csv` and `questions_trivia_v2_holdout.csv` (250 + 250, 0 overlap with the old 500 or with each other; 8551 eligible).
- **Runner:** `run_phase4.py`. Paraphrases go over the API in the background while the GPU runs the placebos. Resumable; logs in `runs/gemma3-4b-phase4.log` (first launch) and `runs/gemma3-4b-phase4.resume.log`.
- **First launch skipped building corrections.** Importing `memory.py` creates an empty `corrections.csv`, so the train/off eval left one behind and the "build if missing" check saw it as built. Caught during train/corrections, which would have run with an empty store and so been a copy of memory-off. Stopped before that output was saved. The runner now checks for rows and refuses to run the arms unless #corrections = #training failures. On the relaunch: 119 corrections for 119 failures (fresh train off = 52.4%, reused from the first launch). Outputs: `runs/gemma3-4b-placebo/`, `runs/gemma3-4b-phase4/`.

## Phase 4 run — results (2026-11-18)

Took 4 launches: the first skipped the corrections build (see setup), then the job was stopped by Claude Code's low-memory reaper twice. Each relaunch resumed from the finished files. Logs: `runs/gemma3-4b-phase4{,.resume,.resume2,.resume3}.log`.

- **All 6 predictions hold** (tables in RESULTS.md). Fresh gated: train 100% (119 fixed / 0 broke), paraphrase 89.4% (98 / 0), held-out = off (0 / 0). Ungated broke 17 / 16 / 10.
- **Gated == simulation, answer for answer:** 0 mismatches in 735 (gated-in train 119, paraphrase 115, held-out 0). So the phase 3 simulation method was exact.
- **Margins:** fresh held-out top-1 max 0.572. Paraphrase own-correction min 0.730 (thinner than phase 3's 0.763). Train right-off (no own correction) max 0.565.
- **Copies:** train 118 / 119 fixes, paraphrase 96 / 102. 0 / 43 broken answers copy a correction. The 4 paraphrase fixes lost under the gate are paraphrases with no own correction (chance flips).
- **Placebo:** lorem 11 fixed / 14 broke, random 13 / 18, against corrections 14 / 15. Pairwise broke overlap across lessons / corrections / random / lorem is 7–11 vs ~2 expected (hypergeom p < 2e-4). 98 / 132 right answers never break under any arm. Broken answers have lower memory-off confidence in every arm (lorem median 0.82, p = 7.6e-8).
- **RAM investigation (why the reaper kept firing):** an eval process holds ~2 GB resident on top of 4.7 GB VRAM. Its ~7.5 GB "private" commit isn't resident and can't be freed: a pre-quantized 8-bit copy, `torch._C._host_emptyCache()` and `_heapmin` all left it unchanged. It's most likely the mmap'd safetensors commit charge. The reaper fires on system-wide pressure (VS Code ~3.6 GB, R ~2 GB, browser). Long runs belong in a user terminal or under `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`.

## Phase 5 setup — weight editing (2026-11-18)

Design, selection rule and predictions pre-registered in RESULTS.md ("Phase 5 design") before the dev sweep finished.

- **Why not LoRA:** `peft` isn't installed. A closed-form MEMIT-style edit is closer to what "weight-space programming" means here (writing specific facts into specific weights), and it needs no training loop.
- **Gemma 3 detail:** `post_feedforward_layernorm` (RMSNorm) sits after `down_proj`, so MEMIT's usual "residual-stream target spread across layers" doesn't hold exactly. The edit targets `down_proj`'s output at one layer, with delta optimized through the norm, which makes the least-squares solve exact for that layer.
- **Dequantization:** `Linear8bitLt` weights are int8 `CB` + row scale `SCB`; W = CB·SCB/127. Kept in fp32 (`FP32Linear`), because bf16 has ~3 significant digits and would round small edit entries (~1e-4 against weights ~0.05) to nothing.
- **Smoke test** (3 dev facts, layer 8): delta converges in 2–21 Adam steps (4–26 s per fact; ~1.2 s/step for a full fwd+bwd through 8-bit). Peak VRAM 5.9 GB. Key token = "?" (verified the encoding matches `apply_chat_template`).
- **Baseline sensitivity:** dequantizing 4 down_projs changes 7/32 answers vs the int8 phase 3 run, and batched vs unbatched differs in 1/8. Hence a fresh unedited baseline in the same pipeline, plus a placebo edit (shuffled answers) as the collateral control.
- **Batched generation:** left padding, batch 16, max 64 new tokens; 0.47 s/question vs 2.7 unbatched.
- **Covariance:** keys from "Question:" onward only (the instruction prefix is identical in every prompt and would dominate), 3000 questions from no eval file, seed 2. Cached in `runs/gemma3-4b-edit/cache/` (gitignored). **This was a bug; see the next entry.**

## Phase 5 dev sweep 1 — stopped, covariance bug (2026-11-18)

I stopped the sweep after 2 of 4 layers (log: `runs/gemma3-4b-edit/dev.log`):

| layer | lam 10 → 10000 | edit | para | drift held-out | drift train-right |
|---|---|---|---|---|---|
| 4 | | 22–28% | 7–8% | 19–30% | 10–23% |
| 8 | (10 → 1000) | 5–6% | 5–8% | 16–18% | 7–9% |

- **Symptoms:** at small lam the solve should reproduce the optimized deltas (NLL ≈ 0), so edit should be near 100%. It isn't, and drift barely moves with lam.
- **Diagnosis** (L4, first 3 facts): at lam 10, ΔW·k at the edited position matches its target exactly (1.528 vs 1.532 of ‖m‖). But at the 30 shared instruction-prefix tokens it is **2.0× ‖m‖ on average, max 17.6×**, and 0.4–0.95× on the question's other tokens. At lam 10000 the prefix effect is still 0.68× while the edit itself drops to a third of its target.
- **Cause:** the prefix is in every prompt, but I left it out of C, so the solve had no reason to leave it alone. The update therefore rewrote the prefix for every question. That gives drift everywhere, and edits fail once the whole prompt (not only the key token) carries the update.
- **No-edit repeat check:** 0 / 20 first tokens differ, so the drift isn't nondeterminism.
- **Fix:** C now covers every prompt token, prefix included (`cov_all_L{layer}.pt`; the old `cov_L*.pt` caches are stale). This is a method fix made on the dev split, before the test split was touched.
- **Second issue:** delta norms are 1.5–3.4× ‖m‖ with WD 0.01. ROME/MEMIT use weight decay 0.5.
- **The prefix fix alone didn't help** (L4, old deltas): prefix spillover fell from 2.0× to 0.05× ‖m‖, but edit stayed 22–32% and drift on 100 held-out questions stayed 18–33% for lam 10 → 1e5.
- **The real cause is the key position.** Every edited key is the question's last token ("?"). Those keys share a large common direction: the mean key is 0.63 / 0.51 / 0.57 / 0.68 of a key's norm at L4 / 8 / 12 / 16, and pairwise cos averages 0.26–0.46. At L4 and lam 10 the solve reproduces every delta exactly (median residual 0.00), yet it adds a median **1.01× ‖m‖ to the "?" token of unseen held-out questions** (0.52× at lam 1e4). The all-token C barely weights that position (1 token in ~58).
- **Fix 2:** C = (E_all[kkᵀ] + E_pos[kkᵀ]) / 2, where E_pos covers only the last-question-token keys of the 3000 covariance questions (`cov_mix_L*.pt`). WD raised to 0.5, the ROME default. Delta caches now carry the WD in their name; the old ones were renamed `*_wd0.01_*`.
- **Pilot (L8, first 30 facts, fix 2):** edit 50–60% for lam 1 → 1e4 (sweep 1 had 5–6%), para 7–10% (n = 29), drift on 100 held-out questions 17–22%. Edit falls at lam ≥ 1e5 (10%, 7%, 3% at 1e5 / 1e6 / 1e7).
- **The drift floor:** a random ΔW of relative Frobenius size 1e-6 / 1e-4 / 1e-3 gives drift 14 / 18 / 12%, against 0% after reset. lam 1e9 (edit ≈ 0) gives 14%. So ~15% first-token drift comes from *any* change to the weights; it's finding 17 again, probably amplified by LLM.int8 re-quantizing activations in later layers. That explains why drift ignored lam in sweep 1. The dev sweep now measures a null floor per layer (3 random 1e-6 perturbations), and the drift criterion is floor + 5 points (RESULTS.md, deviations).
- **Sweep 2** started 2026-11-18 ~16:40 (`runs/gemma3-4b-edit/dev.log`; sweep 1's log is `dev_sweep1.log`). The 30 pilot deltas seeded L8's checkpoint. ETA ~4 h: covariance 6–15 min/layer, 129 deltas ~40 min/layer, 6 lams × ~3 min.
- **Stopping rule I set before the pilot:** if the fixed method still fails the selection criteria on the dev sweep, run the test with the pre-registered fallback and report weight editing as failing in this setup. No further rounds of method tuning.

## Phase 5 dev sweep 2 — L4 and L8 (2026-11-18)

Claude Code's low-memory reaper stopped sweep 2 twice:
- **First stop:** seconds after the start (log `dev_sweep2_killed.log`). Relaunched once the user had freed RAM.
- **Second stop:** 23:37, during the L12 covariance. L4 and L8 were fully scored by then and the L12 deltas were cached.
- **Resume:** I added `dev --layers`, which keeps earlier layers' rows in `dev_sweep.csv` and reruns only the requested ones. Resumed as `dev --layers 12 16` (log `dev_L12_16.log`).

Results. The null floor is the mean held-out drift under 3 random 1e-6 perturbations: 10.9% at L4, 11.3% at L8.

| layer | lam | edit | para | drift held-out | drift train-right |
|---|---|---|---|---|---|
| 4 | 1 / 10 / 100 / 1000 | 24.0 / 25.6 / 24.8 / 26.4% | 6.6–9.0% | 30.0–34.4% | 22.3–25.6% |
| 4 | 1e4 | 27.9% | 6.6% | 20.8% | 11.6% |
| 4 | 1e5 | 10.1% | 7.4% | 13.6% | 3.3% |
| 8 | 1 | 56.6% | 17.2% | 22.0% | 9.9% |
| 8 | 10 / 100 / 1000 | 55.0 / 54.3 / 55.8% | 13.9–15.6% | 21.6–22.8% | 7.4–9.9% |
| 8 | 1e4 | 47.3% | 13.1% | 17.2% | 8.3% |
| 8 | 1e5 | 15.5% | 10.7% | 15.2% | 5.0% |

- **Fix 2 didn't rescue L4:** about 25% edit with 10–23 points of excess drift, the same as sweep 1. At L4 the "?" key doesn't yet carry enough about the specific question.
- **L8 is the best so far:** edit about 55%, para 14–17%, but drift about 11 points over the floor. At lam 1e4 the excess is 5.9, just over the 5-point limit.
- **Deltas:** at L8 they took 6581 s for 129 (L4: 2971 s). The slowdown coincided with RAM pressure on the machine.

## Phase 5 dev sweep 2 — L12 and L16 (2026-11-19)

The laptop slept overnight (L16 deltas 120 → 129 took 7600 s instead of about 100 s). The reaper stopped the run at 11:00 with only L16 lam 1e5 left. I resumed that one config (`dev --layers 16 --lams 100000`, log `dev_L16_1e5.log`; the sweep CSV before it is backed up as `dev_sweep.before_L16_1e5.csv`), after making `--layers` drop only the rows it reruns. Floors: 9.6% at L12, 7.9% at L16.

| layer | lam | edit | para | drift held-out | excess over floor |
|---|---|---|---|---|---|
| 12 | 1 / 10 / 100 / 1000 | 69.8 / 75.2 / 68.2 / 72.1% | 14.8–19.7% | 16.0–19.6% | +6.4 to +10.0 |
| 12 | 1e4 | 59.7% | 15.6% | 13.6% | +4.0 |
| 12 | 1e5 | 13.2% | 10.7% | 13.6% | +4.0 |
| 16 | 1 / 10 / 100 / 1000 | 75.2 / 72.9 / 72.9 / 72.1% | 29.5–32.0% | 17.6–22.0% | +9.7 to +14.1 |
| 16 | 1e4 | 70.5% | 28.7% | 15.2% | +7.3 |

- **Later layers edit better:** about 25% at L4, 55% at L8, 70–75% at L12 and L16. Paraphrase transfer rises too: 7%, 15%, 18% and 30%. The "?" key carries more of the question at depth.
- **No config reaches edit 80%,** so the pre-registered rule fails and the fallback applies. The fallback is the highest edit with drift within floor + 5.
- **L16 lam 1e5:** edit 25.6%, para 15.6%, drift 10.8% (+2.9). Its nulls reproduced exactly (6.0 / 8.4 / 9.2%), so the null floor is deterministic.
- **Selection** (`select_edit.py`, output saved to `runs/gemma3-4b-edit/selection.txt`): **rule FAILED → fallback L12 lam 1e4** (edit 59.7%, para 15.6%, drift 13.6% vs floor 9.6%). Five configs met the drift limit: lam 1e5 at every layer, plus L12 lam 1e4.
- **Test** launched 11:36: `weight_edit.py test --layer 12 --lam 10000`, log `runs/gemma3-4b-edit/test.log`.
  - The reaper stopped it at 12:04 with the three unedited runs saved and 80 / 119 edited deltas checkpointed. Free RAM was 5.8 GB: the browser held 8.6 GB and another project's Python job had started at 11:45.
  - The user chose to resume here rather than in their own terminal: log `test_resume.log`.

## Phase 5 test — results (2026-11-19)

- **Restarts:** after the 12:04 stop, the resume was stopped again at about 15:29. By then all 238 deltas and the three edited generations were done. A second resume (`test_resume2.log`) ran the placebo generations and the comparisons.
- **Scoring:** `analyze_phase5.py` produces `runs/gemma3-4b-edit/analysis.md`. P1, P3 and P5 hold; P2 fails low (para 12.9%); P4 fails badly (placebo installs 2 / 119).
- **Placebo diagnostics:**
  - 11 / 119 placebo answers are unchanged from the unedited run.
  - 9 / 119 start with the shuffled target's first token (unedited: 0), e.g. Morecambe → "Moretti", Farming → "F:Solid Gold".
  - 6 / 119 match some other correction's answer.
  - Delta convergence: edited median NLL 0.016 (97% below 0.1); placebo 0.027 (83% below 0.1).
  - Sizes: median ‖δ‖ 3.4 for edited against 6.8 for placebo; ‖ΔW‖_F 21.9 against 44.8 at L12, lam 1e4.
  - The solve realizes a median 0.73 of each target delta in **both** arms. So the gap is in what 73% of a push achieves: enough to reach a half-known true answer, not enough to reach a false one.
- **Proxy against test:** dev teacher-forced edit was 59.7%, while test generation gets 78.2% right on the corrected questions. Exact teacher-forced match is stricter than the alias grader, and the split differs.
- **Write-up:** RESULTS.md, "Phase 5 — results" (findings 18–21).

## Phase 5 test + Phase 6 setup — tooling (2026-11-19)

The user said to finish Phase 5 and then run the fact-use test, one after the other without stopping for approval, documenting everything.

- **`select_edit.py`** applies the Phase 5 selection rule mechanically to `dev_sweep.csv` and prints the full table and the pick. Its last line is `LAYER LAM`. On L4 + L8 alone it falls back to L8 lam 1e5 (edit 15.5%). No config qualifies.
- **`weight_edit.py test`:**
  - saves the placebo's shuffled targets to `placebo_targets.csv`, for prediction 4;
  - takes `--sets SPLIT=CSV ...` to evaluate other question sets with the same cached test deltas (Phase 6).
- **`build_twohop.py`** (Phase 6 questions, Nemotron over the API, the same model as the paraphrases):
  - For each Phase 4 correction it asks for a two-hop question (the bridge entity described, never named), a direct version (named), and the answer plus aliases, as JSON.
  - Automatic rejections: the two-hop names the bridge or its own answer; the direct doesn't name the bridge; the answer is the bridge.
  - A 4-item trial looked clean: Dickinson → Amherst, R D Wingfield → British, Belarus → Minsk, Numb3rs → CBS. Nationality-type answers are guessable; the memory-off run accounts for that.
- **Two-hop build:** 114 items, 5 rejected (all five because the two-hop question named the bridge entity; listed in `questions_twohop_rejected.csv`; log `runs/twohop_build.log`). No answer appears more than 3 times; the most common are Germany and New York City.
  - Spot checks look right: Mutiny on the Bounty → 1932, Twin Sisters (Dear Abby / Ann Landers) → Sioux City, Tintin → Hergé, Jean-Paul Gaultier → 1952.
  - Some are loosely worded, e.g. Rochdale → 1844, "the town … where the TV series is set". The direct-question filter catches items Gemma can't resolve either way.
- **`agent.answer(query=...)` / `evaluate.py --retrieve-by COLUMN`:** retrieve corrections with another column's text, such as the source question. This is Phase 6's "oracle" retrieval. Prompts are unchanged when the flag is unused.
- **`run_phase6.py --layer L --lam X`:**
  - retrieval arms (direct off; two-hop off / ungated / gated / oracle) in `runs/gemma3-4b-twohop/`;
  - weights arms (off / edited / placebo on both sets) in `runs/gemma3-4b-twohop-edit/`.
  - It's resumable.

## Phase 6 run — results (2026-11-19)

- **Run:** `run_phase6.py --layer 12 --lam 10000` (log `runs/gemma3-4b-twohop.log`) finished without a reaper stop. All generations completed.
- **compare.py crash:** the final `compare()` crashed on the weight-pipeline CSVs, which have no `retrieved_lesson_ids` column. The Phase 5 test had hit the same crash at its end unnoticed: its `*_pairs.csv` were never written, though `analyze_phase5.py` reads the run CSVs directly, so its numbers stand. Fixed in `compare.py` (the lessons column is printed only if present). I regenerated every Phase 5 and Phase 6 pairs file (`runs/pairs_regen.log`), and the counts match the analysis.
- **Scoring:** `analyze_phase6.py` produces `runs/gemma3-4b-twohop/analysis.md`. All 6 predictions hold, P3 (42.6% against a 40% threshold) and P6 (21.4% against 20%) narrowly.
- **"Knows both hops but can't chain" count:** of the 43 weight targets, 34 have the source question right under the edit (`runs/gemma3-4b-edit/train_edited.csv`), and 1 of those 34 two-hop questions is fixed.
- **The 27 oracle failures:**
  - 6 answer the bridge entity itself (Sweden, Caractacus Potts, UAE, TINTIN, Inertia, Henry Higgins).
  - The rest give wrong second hops: Switzerland → Zurich, Numb3rs → Chicago, BlackBerry → Toronto, Priam → Helen, Kix → Kellogg's.
  - One grader near-miss: "First" for "First Amendment".
- **Write-up:** RESULTS.md, "Phase 6 — results" (findings 22–24).
- **Approval scope:** this ends the task list the user approved on 2026-11-19 (finish Phase 5, then Phase 6). Next steps need the user's approval.

## Phases 7–9 setup (2026-11-19)

The user approved all three proposed next steps ("do them all"). The approval covers only these; after them, ask again. Each is pre-registered in RESULTS.md before its runs.

- **Phase 7, chain prompt:**
  - `agent.build_prompt(style="chain")` uses `CHAIN_INSTRUCTION` ("First name what it describes, then answer…", reply as `Entity:` / `Answer:` lines).
  - `agent.final_answer()` takes the text after the last "Answer:". `evaluate.py --style chain` grades only that and stores the full reply.
  - The default prompt is unchanged.
- **Phase 8, near-duplicates:**
  - `build_neardup.py`: Nemotron changes as few words of each Phase 4 question as possible so that the answer differs.
  - The trial item reworded Dickinson's description as "author … 1,000 letters" → Mark Twain, which is factually shaky. So the primary measure is copy harm (the answer contains the stored A), which doesn't depend on B being right.
  - `build_twohop.parse` was generalized to `parse_json(text, keys)`, shared by both builders; its behavior is unchanged.
- **Runner:** `run_phase78.py` runs Phase 7 (`runs/gemma3-4b-chain/`), then Phase 8 (`runs/gemma3-4b-neardup/`) once `questions_neardup.csv` exists. It's resumable.
- **Phase 9, MEMIT:**
  - `memit.py` (design in its docstring and RESULTS.md). `weight_edit.Editor(layers=...)` now takes the set of layers to dequantize (default unchanged).
  - `build_rewordings.py` writes `rewordings_trivia.csv` for dev and `rewordings_trivia_v2.csv` for test.
  - Covariances for L10 and L14 are new; L8, L12 and L16 reuse `cov_mix`. Those were computed with L4 also dequantized, which makes a negligible difference to the keys at L8 and above.

## Phase 7 run — results (2026-11-19)

- **Run:** `run_phase78.py` finished the three chain arms (log `runs/gemma3-4b-phase78.log`), then stopped as designed because `questions_neardup.csv` didn't exist yet. Scoring is in `analyze_phase78.py 7` → `runs/gemma3-4b-chain/analysis.md`.
- **Predictions:** all 5 fail. oracle_chain fixes 23 / 47 targets (oracle: 20) but breaks 18 / 36 right answers (oracle: 4). off_chain alone breaks 16.
- **Slot confusion** (post-hoc counts):
  - The Entity line holds the *final* expected answer in 15 / 19 / 19 of 114 replies (off / gated / oracle chain).
  - Full swaps (entity = answer and answer = bridge) occur 1 / 3 / 2 times.
  - Of oracle_chain's 18 breaks, 6 have the right answer on the Entity line.
- **Lenient rescoring** (expected answer anywhere in the reply, post hoc): off_chain 8 / 47 targets with 12 / 36 broken; gated_chain 24 / 11; oracle_chain 27 / 12.
- **Write-up:** RESULTS.md, "Phase 7 — results" (findings 25–26).

## Phases 8–9 — API builds and reaper (2026-11-19 evening)

- **Rate limits:** running the near-duplicate and rewording builds at the same time hit Nemotron rate limits (15–30 s sleeps). Near-duplicates crawled (about 40 / 119 in 3 h), while the dev rewordings finished: 244 for 129 questions, 7 with fewer than 2.
- **Reaper stop at 19:33:** it stopped all three background jobs (near-duplicate build, test rewording build, MEMIT smoke test) moments after the smoke test started. Free RAM was 7.9 GB. Neither builder saved partial work, so their progress was lost.
- **Fix:** both builders now append each finished item to `<out>.partial` and skip finished items on restart. I restarted them as one sequential chain (log `runs/api_builds.log`), so they no longer compete for the rate limit, and reran the smoke test.
  - The first restart crashed on an empty-frame bug in the new resume code (missing `source_question` column); fixed and restarted.
- **Builds done:**
  - `questions_neardup.csv`: 118 near-duplicates, 1 rejected (its answer was the original's).
  - `rewordings_trivia_v2.csv`: 229 rewordings for 119 questions, 5 with fewer than 2.
- **Covariances:** L10 and L14 computed (`cov_mix_L10/14.pt`). L14 took about 1.6 h, the machine was busy.
- **MEMIT smoke test 1** (`runs/memit_smoke.log`, 3 facts, lam 1000) showed the residual-target design can't work on Gemma 3:
  - The residual stream after L16 has norms in the tens of thousands, so the clamped residual delta (0.75 ‖h‖) asked for per-layer residual steps of median 4,200–19,900.
  - Every MLP output passes through `post_feedforward_layernorm`, whose output size is bounded, so no down_proj change can supply that. The numerical norm-inverse error was 0.85–0.92, and after all 5 layers |z − h| / |z| stayed at 0.51–0.52.
  - Teacher-forced edit success was 1 / 3 without aug and 0 / 3 with it. VRAM peaked at 8.13 GB, Windows shared memory included.
- **Method change** (before any Phase 9 dev or test result):
  - Targets are now in down_proj-output space. Per fact, one delta per layer for all 5 layers, optimized jointly through the norms, with weight decay summed over layers (Phase 5's settings: clamp 4 ‖m‖, WD 0.5).
  - The layers are then solved in order, re-run after each edit, each to its target m_l + delta_l.
  - This keeps MEMIT's "spread over layers, solve sequentially" and drops the residual-target step that Gemma's post-norm makes infeasible. The RESULTS.md Phase 9 design records the deviation. Smoke test 2: `runs/memit_smoke2.log`.
- **Smoke test 2** (the first launch was stopped by the reaper during model load and rerun):
  - Every layer's solve is exact (residual 0.01–0.06), and deltas are 0.7–1.5 ‖m‖ per layer.
  - The aug arm installs 3 / 3 facts and 5 / 6 rewordings; no-aug only 1 / 3.
  - **Bug:** targets were v_l = m⁰_l + δ_l, with m⁰ the *unedited* output. In the joint optimization, downstream layers' outputs already carry the upstream deltas' effect, so the solve aimed layers 10–16 at the wrong values.
  - **Fix:** take v_l from a forward pass with all deltas applied (each layer's output there plus its own delta). Smoke test 3: `runs/memit_smoke3.log`.
- **Smoke test 3:** aug 3 / 3 facts and 6 / 6 rewordings. No-aug is still 1 / 3, though every solve is exact at the key (residual ≤ 0.06). Probably the same within-prompt spillover onto other tokens that Phase 5's diagnosis found, with 5 layers edited. 3 facts settle nothing; the dev sweep measures it. VRAM peaks at 7.7 GB.
- **Launched (one chain, log files as named):**
  - Phase 8 evaluations (`run_phase78.py` skips the finished Phase 7 arms): `runs/gemma3-4b-phase8.log`.
  - Then the Phase 9 dev sweep (`memit.py dev`, lam 1e2 / 1e3 / 1e4 / 1e5 per arm): `runs/gemma3-4b-memit-dev.log`.

## Open follow-ups (not done tonight)

For the **strategic forward plan** (two-track memory experiment + the broader human-cognition arc), see RESULTS.md → "Where this goes next." The items below are the *tactical* leftover work from the current experiment.


- Re-run seen-40 baseline + memory-on with Llama to repopulate `results_baseline.csv` / save a `results_memory.csv`. The held-out result files are saved; the seen-40 attempt files were overwritten by the held-out runs and only exist in logged stdout.
- Step 4 prompt v3: explicitly steer the model toward identifying *factual gaps* vs *process errors* as distinct lesson types. Currently it conflates them.
- Curated held-out v2: pre-screen candidate held-out questions against the target model and keep only the ones it fails. Current held-out was designed by hypothesizing failure modes; a model-targeted design would have actual signal.

## Phases 8–9 — runs finished (2026-11-20)

- **Chain finished cleanly**, with no reaper stop: Phase 8 evaluations (`runs/gemma3-4b-phase8.log`), then the Phase 9 dev sweep (`runs/gemma3-4b-memit-dev.log`).
- **Phase 8:** `analyze_phase78.py 8` → `runs/gemma3-4b-neardup/analysis.md`. P1, P3, P4 and P5 hold; P2 fails narrowly (gated copy harm 16 / 118 = 13.6% against ≥ 15%, but 15 / 63 among items the gate let through).
  - Post hoc (scratchpad `p89extra.py`): copy harm by cosine bin is 1 / 38 (< 0.6), 0 / 17, 2 / 22, 5 / 18, 8 / 23 (≥ 0.9).
  - The 3 memory-off copies are Gemma's own wrong answers that coincide with the stored one: Rio for the 1997 beach volleyball item, Neil Young for the other anagram, and Joan Crawford for "Which Bette's career revived…?".
  - 55 / 118 items are below 0.7 cosine to their source, because Nemotron changed more than "as few words as possible".
- **Phase 9 selection bug:** `memit.py select` printed "floor nan%" because pandas parses the arm name `null` as NaN. Fixed with `keep_default_na=False, na_values=[""]` in `select()` and in the `dev` resume read. That resume read would also have mislabelled the null rows on a restart; it didn't matter here, since the sweep ran in one go.
  - With the correct floor (9.2%, limit 14.2%), no λ in either arm qualifies (lowest drift 16.4% memit, 19.2% memit_aug).
  - Per the pre-registration, **neither arm was tested**. I didn't extend the λ grid, since that would be tuning past the registered plan, so it's left as a candidate needing a go-ahead.
- **Rewording vs test-paraphrase similarity** (promised above): dev median cos 0.942 (best of 2: 0.960; 45% ≥ 0.95), test 0.923 (0.936; 30%). The paraphrases' own cosine to the original is 0.945 / 0.930. So memit_aug's dev paraphrase gain (55–67% against 21–32%) is mostly near-duplicate keys.
- **Write-up:** RESULTS.md "Phase 8 — results" (findings 27–28), "Phase 9 — results" (findings 29–30), intro bullets for Phases 7–9, "Where this goes next" and Files updated.
- **The approved task list (Phases 7, 8, 9) is now complete.** Further work waits for the user's go-ahead.

## Phases 10–12 — setup (2026-11-20)

- **Approval:** the user said "commit and push the change and then do them all". That covers the commit (`38149aa`, pushed to main; the empty root `corrections.csv` and the `*.partial` resume files were left out, and `*.partial` is now gitignored) and the three proposed items, numbered Phases 10–12. The designs were pre-registered in RESULTS.md before any run.
- **New code:**
  - `build_subjects.py`: subject spans over the API, exact substrings, retried with feedback, NONE → "?" fallback.
  - `build_neardup2.py`:
    - cos ≥ 0.8 and a Llama 3.3 70B cold-answer check on B;
    - retries feed the rejection reason back, because at temperature 0 a plain retry repeats itself;
    - one fixed column layout for accepted and rejected rows in `.partial`. build_neardup.py wrote 2-column reject rows under its 8-column header. That was harmless there (rejects were never read as "ok"), but it isn't repeated.
  - `fit_gate.py`: run / score / analyze, with end-to-end results composed from the off and gated runs.
  - `subject_edit.py`: a `weight_edit.Editor` subclass whose `encode` returns the span's last token. CLAMP 2.0; layers 4 / 8 / 12; λ 1e4–1e7; null floors copied from phase 5's sweep.
- **Subject-span quality, first items:** spans are often a description, not a name ("writer" for the Oscar Wilde question, "Germany" for "name the 9 countries surrounding Germany"). That is TriviaQA's style, and the dev sweep reports transfer split by whether the span appears in the paraphrase.
- **Subject-edit smoke test** (scratchpad `subj_smoke.py`, 4 dev facts, L8):
  - The key lands on the span's last token, for example " Wyman", and "4" of "…trial of 1924".
  - Deltas converge in 1–21 steps. At λ 1e4, 3 / 4 facts install; at λ 1e6, 0 / 4. VRAM peaks at 7.5 GB.
  - The grid stays as pre-registered.
- **Launched:**
  - API: spans (dev, then test; `runs/build_subjects.log`), and in parallel the near-duplicate builds (dev, test, then verifying phase 8's set; `runs/build_neardup2.log`). Different calls overlap, so watch for rate limits.
  - GPU: the Phase 12 dev sweep, queued to start when `subjects_trivia.csv` is complete (`runs/gemma3-4b-subject-dev.log`).
- **Verifier retired:** `meta/llama-3.3-70b-instruct` returns HTTP 410 (end of life 2026-08-26). The first build stopped on its first verification, with nothing saved. The verifier is now `mistralai/mistral-large-4-1t-a52b`, a different family from Nemotron and Gemma; RESULTS.md records this as a deviation before any result. The 410 log is kept as `runs/build_neardup2_llama410.log`.
- **API stalls:** the near-duplicate build stalled about 30 minutes per item.
  - Short calls return in 2–4 s, but real calls took 30–160 s (Nemotron) and up to 121 s (Mistral).
  - A stalled request could wait 600 s × 3 inside the OpenAI client, then again in `_with_retry`. The retry print wasn't flushed, so none of it showed in the log.
  - `llm_client.py` gained `LLM_TIMEOUT`, `LLM_MAX_RETRIES` and `LLM_LOG_CALLS` (per-call timing), all opt-in with defaults unchanged. `build_neardup2.py` now logs each rejected attempt.
  - No 429s today. So the dev build, test build and phase 8 verification now run as three parallel processes, each with its own files (logs `runs/build_neardup2_{dev,test}.log`, `runs/build_neardup_verify.log`). The `--verify` pass isn't resumable; at 118 calls it is cheap to redo.
- **Dev spans done** (`subjects_trivia.csv`): 104 / 129 have a span and 25 are NONE (they keep the "?" key). 7 needed more than 1 try. Most spans are proper names ("Moonraker", "EastEnders", "FD Roosevelt"); some are descriptions ("writer", "husband"). Of the 122 dev paraphrases, 69 contain their source's span verbatim.
- **Phase 12 dev sweep started** at 16:04 (`runs/gemma3-4b-subject-dev.log`).
- **Parallel API streams made it worse.** With 4 streams (spans, dev, test, verify), calls began hitting the 300 s timeout. A direct probe at 16:2x took 72 s (Mistral) and 102 s (GLM) for a one-line question, which looks like an account-level queue on the shared API. I went back to 2 streams: the test spans, plus one near-duplicate chain (dev, then test, then verifying phase 8's set). Expect hours for the near-duplicate sets, at about 5 minutes per source with tries and verification.
- **Test spans done** (`subjects_trivia_v2.csv`): 95 / 119 have a span, 24 are NONE. 67 of the 115 test paraphrases of edited questions contain their source's span verbatim (the prediction 3 split). With that, the near-duplicate chain is the only API job left.
- **Reaper stop and restart:** at about 17:15, Claude Code's memory reaper killed every background job: the Phase 12 sweep (L4 at 40 / 129 deltas, checkpointed in `deltas_subj_c2_dev_wd0.5_L4.pt.partial`), the dev near-duplicate build (3 sources in its `.partial`), and the queued test build and verification (not started). Free RAM was 6.5 GB of 23.7 GB, with Chrome the largest user. With the user's go-ahead, both were restarted at 10.9 GB free and resume from their checkpoints: the sweep, and one near-duplicate chain (dev, test, verify; verify log `runs/build_neardup2_verify.log`).
- **API timeouts stop the build:** soon after the restart, one generate call timed out at 300 s on all four tries (`_with_retry`'s 15 / 30 / 60 s waits, then a final try), and the dev build exited. That left 4 sources done. The chain now runs each build in a shell loop: up to 10 tries per build, 300 s apart. The dev and test builds resume from their `.partial`; the verify pass starts over, which is cheap. Calls that do succeed take about 125 s each.
- **The timeouts are long reasoning, not a stalled API.** A probe at 19:5x returned in 2 s (Nemotron) and 46 s (Mistral). Nemotron is a reasoning model, and at temperature 0 the same prompt seems to reason past 300 s every time, so retrying under the same timeout repeats the failure. The chain was restarted with `LLM_TIMEOUT=1200` (the client default was 600); the retry loop is unchanged.
- **GPU contention (20:35):** the sweep slowed about 15× after the restart. 120 / 129 L4 deltas were saved at 19:16 and none since. The int8 warning (one line per int8 matmul) now grows by about 234 lines a minute, roughly one forward pass a minute. Another project's job (`ecg-scg`, `scripts.rhc`, started 18:30) holds about 460 MB on the same 8 GB GPU. With the sweep's own 6.6 GB, the editor's peak (7.5 GB) no longer fits, and Windows most likely spills into shared system memory. I left the other job alone: it isn't part of this work.
- **One prompt hangs every time (20:4x):** on the 5th dev source, the try-2 generate call (with feedback) timed out at 1200 s on all four `_with_retry` attempts, which is 80 minutes, and the build exited. Each restart reached the same prompt and hung again. Fix (a deviation from the design, recorded in RESULTS.md):
  - With `LLM_NO_TIMEOUT_RETRY=1` (new, opt-in), `generate` doesn't retry timeouts; 429s, 5xx and connection errors are still retried.
  - In `build_neardup2.py`, a generator timeout rejects the source ("the generator timed out"), so it counts against the yield. A verifier timeout counts as one failed try, with feedback asking for a simpler question.
  - In `--verify`, a timeout is recorded as `TIMEOUT`, to be counted apart from real failures.
  - Restarted with `LLM_TIMEOUT=600`, because successful calls have taken at most about 160 s.
- **Same source, a different error (21:1x):** with timeouts no longer retried, the same prompt now fails with a retried error. The retry message said "rate-limited" for every error type, so it was unclear which. `_with_retry` now prints the exception class. In `build_neardup2.py`, a 5xx after every retry (NVIDIA's gateway returns 504 on hung requests) is now treated like a timeout (`HUNG`). Rate limits still stop the build, which the shell loop retries.
- **Phase 12, first dev row (L4, λ 1e4; deltas done at 23:21, about 4 h late because of the GPU contention):**
  - edit 66.7% (the "?"-key fallback items: 40%); paraphrase 32.0%, split into 43.5% for paraphrases containing the span and 17.0% for those without (2.6×);
  - held-out drift 19.2% against L4 null runs of 9.2 / 12.4 / 11.2%, so above the limit; train-right drift 7.4%.
  - Larger λ should cut drift, and the selection is made after the whole grid. No test yet.
- **L4, λ 1e5:** edit 48.8%; paraphrase 25.4% (span 34.8%, no span 13.2%); held-out drift 14.4%, train-right 4.1%. The L4 floor is the mean of the null runs, 10.9%, so the limit is 15.9%. This config is within the drift limit and is a fallback candidate (it misses the 80% edit rule). Correction: the λ 1e4 row above is over the limit (19.2% > 15.9%).
- **L4, λ 1e6:** edit 15.5%; paraphrase 13.9% (span 17.4%, no span 9.4%); held-out drift 12.8%, which is within the limit; train-right 5.8%.
- **L4, λ 1e7:** edit 5.4%; paraphrase 9.0% (span 10.1%, no span 7.5%); held-out drift 10.8%, at the floor; train-right 5.0%. Paraphrase is above edit here because the paraphrase proxy counts paraphrases Gemma already answers right without any edit. L4 is done, and L8's deltas start now.
- **Second reaper stop (2026-11-21, 09:43): the laptop slept, then hibernated.**
  - Sweep: L4 is complete (the 4 rows above). L8 has 90 / 129 deltas checkpointed, last at 00:53. Those 90 took about 23 minutes (about 15 s each), so the GPU contention had ended by then.
  - Near-duplicate dev build: 19 / 129 sources, 8 accepted (42%), last row at 00:49; its log ends at 04:45.
  - *Correction:* I first blamed a 9-hour stall on memory pressure. The System event log shows otherwise. The laptop entered Modern Standby on idle at 00:26 (the AC sleep timeout is 5 minutes) and hit its battery-drain budget at 01:28 (it was on battery). It hibernated at 04:46 ("Standby Battery Budget Exceeded") and resumed at 09:42. In standby, desktop processes are throttled or suspended, which explains both the stall and the near-duplicate log ending at 04:45. The reaper killed both jobs during the resume, when memory is briefly short.
- **Restart (09:45, user: "finish it"):**
  - The sweep resumes L8 from 90 deltas.
  - The near-duplicate dev build (then the phase 8 verify) and the test build now run as 2 parallel streams, each in the retry loop. Successful calls averaged 85 s (Nemotron, max 276 s) and 82 s (Mistral, max 218 s) over 63 calls, so the 600 s timeout stays.
  - Keep-awake: a helper (scratchpad `keep_awake.py`) holds `SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)` while any `subject_edit` / `build_neardup2` / `fit_gate` process is alive and the laptop is on AC. That is the same request the ecg-scg job's wrapper uses. It is released on battery and exits 30 minutes after the last job; no power settings are changed.
  - The ecg-scg job is running again (`scripts.rhc`, PID 45844, about 380 MB of GPU memory), so the GPU contention may be back.
- **Two slowdowns found after the restart (10:30):**
  - *Timeouts were still retried.* In the openai SDK, `APITimeoutError` subclasses `APIConnectionError`, so leaving it out of the retryable tuple changed nothing. Every hung prompt still cost up to 4 × 600 s, which accounts for about 2 of the 3.5 hours overnight (3 hangs). `_with_retry` now takes a `no_retry` tuple; `LLM_NO_TIMEOUT_RETRY=1` passes `(APITimeoutError,)`, checked with a stub (a timeout raises at once, a connection error is still retried). The retry message now also shows how long the failed call took. Connection errors (`APIConnectionError`) became frequent after the laptop resumed; they are still retried.
  - *The sweep was spilling out of VRAM.* It had 6.2 GB dedicated plus 344 MB in shared system memory. The GPU read 100% but drew only about 26 W, so it was stalled on transfers. In 42 minutes, not one checkpoint (10 deltas) was written, against about 2.5 minutes uncontended. Other processes hold about 1.5 GB of the 8 GB (the ecg-scg job 381 MB, Chrome and others about 150–210 MB each). Two memory fixes, both bit-identical:
    - The fp32 base copies of the edited `down_proj`s (4 × 105 MB) can live on the CPU through `Editor.BASE_DEVICE`. Only `SubjectEditor` sets it. Phases 5 / 9 keep theirs on the GPU, because their null perturbations draw from the weight's device generator.
    - `compute_delta` now returns `k.clone()`. A key was a view into the whole captured [seq, 10240] activation, about 2.4 MB instead of 40 KB, which is why the L8 checkpoint is 218 MB for 90 keys. Loaded checkpoints are compacted the same way.
  - All three jobs were restarted on the fixed code. The L8 deltas resume from 90; nothing past 90 had been checkpointed.
- **Third reaper stop (10:35):** about a minute after the restart, the reaper killed all four background jobs: the sweep, both near-duplicate builds and the keep-awake helper. The sweep died while loading the model. Transformers maps the 8.6 GB bf16 checkpoint while it quantizes onto the GPU, on top of the two builds (about 600 MB each), Chrome (2.4 GB), VS Code (1.7 GB), Notion and Edge. Free RAM was 8.3 GB before the restart and 11.5 GB after the kills. The ecg-scg job had also exited by then. Nothing was lost: L8 is still at 90 / 129 deltas, the dev near-duplicate build at 19 sources (8 accepted), and the test build had saved nothing yet. Per Claude Code's rule, these are restarted only when the user asks.
- **Restart, staggered (10:38, user's choice):** the sweep started alone, and its model was loaded by 10:40 (free RAM 9.5 GB, sweep 2.4 GB). The two near-duplicate builds and the keep-awake helper started after that, so the load spike didn't overlap with them.
- **Phase 12, L8 λ 1e4 (11:44):** edit 76.0%, paraphrase 29.5% (span 39.1%, no span 17.0%), held-out drift 11.2%, train-right 9.9%. The L8 floor is the mean of 12.0 / 9.2 / 12.8% = 11.3%, so the limit is 16.3% and this config is within it. It is the best fallback so far, but still under 80% edit. L8's 129 deltas took 15–22 s each after the VRAM fix. Scoring a λ takes much longer than optimizing: the first L8 λ came out about 47 minutes after the deltas were done.
- **Long connection drops treated as hangs (11:4x):** after the timeout fix, the test build spent an hour on its first source. Three `APIConnectionError`s came after 340, 340 and 520 s, each followed by a retry of the same prompt. These look like the gateway cutting a long reasoning request. With `LLM_HANG_AFTER=300` (new, opt-in), `_with_retry` turns a connection error that came after more than 300 s into an `APITimeoutError`. That isn't retried, and `build_neardup2.py` rejects the source as "timed out". Quick drops are still retried (one dev drop came after 97 s). This was checked with stubs: a slow drop gives a timeout after 1 call, quick drops get 4 calls, and a blip followed by success returns. Both builds were restarted with it from dev source 24 / test source 0, and RESULTS.md's deviation note is updated.
- **L8, λ 1e5 (11:53):** edit 47.3%, paraphrase 23.0% (span 29.0%, no span 15.1%), held-out drift 12.8% (within the limit), train-right 4.1%. It was scored about 9 minutes after the λ 1e4 row, so a normal λ takes about 10 minutes. The first one's 47 minutes was a one-off, most likely RAM pressure while the builds were restarting (free RAM was 5 GB). Projection: L8 done about 12:15; L12 deltas plus 4 λ about 13:30; then select and test.
- **L8, λ 1e6:** edit 10.9%, paraphrase 10.7% (span 13.0%, no span 7.5%), drift 12.0%, train-right 5.8%. **L8, λ 1e7:** edit 2.3%, paraphrase 5.7% (span 4.3%, no span 7.5%), drift 10.0%, train-right 3.3%. L8 is done (about 12:15); L12's deltas start now.
- **L12, λ 1e4 (about 12:50):** edit 76.7%, paraphrase 28.7% (span 34.8%, no span 20.8%), held-out drift 15.2%, train-right 10.7%. The L12 floor is the mean of 9.6 / 11.2 / 8.0% = 9.6%, so the limit is 14.6% and this config is over it (by 0.6 points, or 1–2 of 250 held-out questions). The first L12 λ took about 12 minutes; during it free RAM was 4.9 GB and Windows had trimmed the sweep's working set to 1.3 GB.
- **L12, λ 1e5:** edit 47.3%, paraphrase 21.3% (span 27.5%, no span 13.2%), drift 14.0% (within the 14.6% limit), train-right 5.0%. **λ 1e6:** edit 7.8%, paraphrase 10.7%, drift 11.2%. **λ 1e7:** edit 3.1%, paraphrase 10.7%, drift 10.4%. The sweep is done (13:2x).
- **Selection (`runs/gemma3-4b-subject/selection.txt`):** the rule failed (no config has edit ≥ 80% within floor + 5), and the fallback picks **L8, λ 1e4**: edit 76.0%, paraphrase 29.5%, drift 11.2% against a floor of 11.3%. "Layers missing: [16]" is expected; phase 12's grid is 4 / 8 / 12. The test started at 13:2x (`runs/gemma3-4b-subject-test.log`) with 9.3 GB of RAM free.
- **The hangs are a 340 s gateway cut.** Every converted drop in the test log came after exactly 340 s; a few other calls ran into the 600 s client timeout. Most hangs happen on try 3 or 4, when the prompt carries feedback on earlier attempts that already failed on wording. Streaming would probably get past the cut but makes those calls longer still, so the hang rule stays, and phase 10's yield is reported both with and without hung sources.
- **Phase 8 verify moved off the critical path (13:4x):** at about 18 sources an hour across the two builds, test should finish around 23:00 and dev around 03:00. The verify pass (118 Mistral calls, about 2.5 h) was chained after dev, so it would have run on top of that. It now runs as a third stream (`runs/build_neardup2_verify.log`). `verify_set` skips if `questions_neardup_verified.csv` already exists, so the chained run becomes a no-op. Progress at 13:45: dev 41 / 129 (15 accepted, 9 hung), test 16 / 119 (5 accepted, 6 hung). The Phase 12 test's first output: `train_edited` 89.6% accuracy.
- **Phase 12 test, edited arm, first outputs:** train 89.6% (phase 5 edited 87.6%, off 53.6%), paraphrase 60.4% (phase 5 51.5%, off 46.0%), held-out 44.0% (off 46.4%). The held-out totals match phase 5 exactly (12 broken, 6 fixed), so I checked that it isn't a copied file. Only 71.2% of the held-out answers equal phase 5's. Of the 12 broken, 8 are the same questions in both edits; of the 6 fixed, 3 are. Some held-out answers look fragile to any edit, and the placebo arm will show how many.
- **Phase 12 test done (about 15:00) and written up** (RESULTS.md, "Phase 12 — results"; `runs/gemma3-4b-subject/analysis.md`). The edited arm's deltas took 27 min and the placebo's 53 min (RAM pressure again). Predictions: 1 holds, 2 holds (31 / 101 against 13 / 101), 3 fails (span ratio 1.46×), 4 fails narrowly (4 / 43 against placebo 1 / 43 + 5 points), 5 fails (12 broken; placebo 16), 6 holds (9 / 119). Same-layer dev check against phase 5's L8 λ 1e4 row: subject key with clamp 2 gives 76% / 29.5% / 11.2% (edit / para / drift), the "?" key with clamp 4 gives 47% / 13.1% / 17.2%. First draft errors, caught before saving: "9 of 12 within the limit" (it is 10), and "8 fallback facts install" (it is 11 / 25; the 8% was the L4 λ 1e5 row).
- **Phase 11 scoring started on the free GPU** (`fit_gate.py score`, `runs/gemma3-4b-fitgate-score.log`) for the sets that already exist. The two near-duplicate-2 sets are skipped until they're built; a later rerun adds just those.
- **Fourth reaper stop (15:12):** every job was killed again: both builds, the verify pass, Phase 11 scoring and the keep-awake helper. It happened as `fit_gate.py score` was loading Gemma (the same load spike as at 10:35), with three API streams running and Vivaldi at 4.4 GB. Saved: dev 54 / 129 sources (17 accepted, 17 hung), test 28 / 119 (12 accepted, 9 hung). Scoring had written no output yet, and the verify pass (about 60 / 118 done, not resumable) has to start over. Just before the kill, the dev build had also exited once after exhausting its retries on quick connection errors; the shell loop would have restarted it. Free RAM afterwards: 9.9 GB. Waiting for the user before restarting.
- **Staggered restart (user's choice, 15:2x):** `fit_gate.py score` ran alone and scored every set that exists so far: dev_para 236 (gate fired 123), train 250 (119), paraphrase 235 (115), held-out 250 (0), two-hop 114 (105), phase 8 near-duplicates 118 (63, matching phase 8's own count). After it exited, the two builds, the verify pass (from scratch) and the keep-awake helper restarted. The neardup2 dev and test sets will be scored once they are built.
- **Verify paused again (16:48):** with three API streams, the builds slowed to about 9 sources an hour, down from about 18 with two (dev +2, test +4 in 39 minutes). The verify pass also began timing out on items that passed before (item 20 confirmed in the first run, TIMEOUT now). Timeouts would bias P5, so verify was stopped. It reruns from scratch as the second stream once one of the builds finishes. Progress: dev 62 / 129 (21 accepted), test 33 / 119 (13 accepted).
- **Sleep produced false hangs (found 19:16):** at 16:30 the laptop went onto battery, and the keep-awake helper released its request (by design, so it never drains the battery). Windows then sat in Modern Standby for most of 16:53–19:16, and the builds made only 14 sources in 2.5 hours. While the machine slept, open requests died. Afterwards `_with_retry` saw connection errors "after" 946, 2346 and 2248 s, took them for gateway cuts (> 300 s) and rejected those sources as hung. Fix:
  - A failure that took longer than the client timeout allows (`LLM_TIMEOUT` + 60 s) means the process was suspended. It is retried without using up a retry. Checked with a stub clock: a 2346 s drop then success, a 946 s timeout then success, a 340 s cut gives a timeout, a 600 s timeout gives a timeout, quick drops are retried 3 times, and a blip then success works. Timeouts that end a try are now logged with their elapsed time.
  - The partials were backed up (`runs/neardup2_{dev,test}.partial.bak_sleep`). The sleep-affected hang rows were removed so the restarted builds redo them: dev [61] (946 s), [68] (2346 s), [62] (timeout length not logged, inside the standby window); test [39] (2248 s), [32] (same as dev [62]). The other hang rejections in that window show the 340 s gateway signature and stay.
  - Restarted at 19:2x from dev 66 and test 39 rows.
- **Dev near-duplicate set done (2026-11-22, about 01:40):** 51 accepted from 129 sources (`questions_neardup2_dev.csv`, rejections in `questions_neardup2_dev_rejected.csv`). The verify pass started as the second stream; test was at 103 / 119. Phase 11 scoring of the dev set waits for the test set, so the model loads once.
- **Test near-duplicate set done (about 03:00):** 41 accepted from 119 sources (`questions_neardup2_test.csv`). GPU steps started, one after the other: `fit_gate.py score` (adds dev_neardup2 and neardup2), then `fit_gate.py run` (off and gated evaluations of the test set; log `runs/gemma3-4b-fitgate-run.log`). Verify is still running on the API.
- **Fifth reaper stop (about 03:02):** the GPU step (`fit_gate.py score`, during its model load), the verify pass (about 65 / 118, its second lost run) and the keep-awake helper were killed. No new score files were written. Free RAM afterwards: 10.1 GB, with Vivaldi at 3.7 GB.
  - `verify_set` is now resumable: it appends one row per item to `questions_neardup_verified.csv.partial` and skips the items already done. Checked with a stub verifier killed on item 3: the rerun made only the 2 missing calls, and a literal "NONE" reply survived (`keep_default_na=False`).
  - Remaining: score dev_neardup2 + neardup2, then `fit_gate.py run` (GPU, about 30 min total); verify (118 API calls, about 2 h); the Phase 10 / 11 analyses and write-ups. Waiting for the user before restarting.
- **GPU steps done, staggered (user's choice, about 03:1x–03:4x):** `fit_gate.py score` added dev_neardup2 (51, all fired) and neardup2 (41, all fired); `fit_gate.py run` produced `neardup2_{off,gated}.csv`. The verify pass then started alone (resumable).
- **Phase 10 / 11 analyses and write-ups** (RESULTS.md, "Phase 10 — results" and "Phase 11 — results"; Phase 12's findings renumbered to 34–36 so they stay in document order):
  - Phase 10: P1 fails as counted (39.5% / 34.5%; 56.7% / 53.2% without hung sources), P2 holds, P3 fails by one item (8 / 41), P4 holds (10 / 19). P5 is pending the verify pass.
  - Phase 11: P1 fails narrowly (ce blocks 82.9% of phase 10's near-duplicates), P2 holds, P3 holds (self-check: copy harm 24 → 8, paraphrase −0.9 points), P4 fails (self blocks 2 / 23 two-hop fixes), P5 holds.
  - Extra numbers for P4: across the 105 two-hop questions where the gate fires, the self-check blocks 27.6%, ce 23.8% and minilm 57.1%. Gemma's first token on fired near-duplicates is "No" on 58 / 63 (phase 8) and 37 / 41 (phase 10).
- **My miss: the keep-awake helper wasn't restarted after the 03:02 stop.** The laptop slept from about 03:45 to 08:36, and the verify pass made no progress (no `.partial` rows). The new suspension handling kept it from recording false results. Helper restarted at 08:5x.
- **Verify pass done (12:1x):** 97 / 118 confirmed on the first pass, with 13 TIMEOUTs counted as not confirmed (97 / 105 without them). P5 (≥ 60%) holds either way. The 13 timed-out items are retried once (first pass backed up to `runs/neardup_verified.first_pass.{csv,partial}`). Item 20 was confirmed in an earlier killed run and timed out in this one, so the timeouts depend on API state, not on the item.
- **Verify retry done (about 12:4x):** of the 13 timed-out items, 5 were confirmed, 1 was not, and 7 timed out again (340 s gateway cuts or 600 s client timeouts). Final: 102 / 118 confirmed (86.4%), 102 / 111 without timeouts. `analyze_phase10.py` rerun; RESULTS.md Phase 10 P5 filled in (holds). Phase 8's gated copy harm is 10 / 102 among confirmed items against 6 / 16 among the rest, so unconfirmed B's account for a disproportionate share of phase 8's copies. Phases 10–12 are all written up; the approved list is finished.

## Phase 13 — the self-check gate on a fresh split, run live (2026-11-22)

The user approved candidate 1 ("go with the recommended one"). The design and predictions were written into RESULTS.md before any data was built.

- **Split:** `run_phase13.py split` downloads TriviaQA rc.nocontext validation (`mandarjoshi/trivia_qa` on the Hub; the earlier copy was no longer on disk) and calls `build_triviaqa.build` with seed 2, excluding the phase 2/3 and phase 4 files. 8051 eligible (phase 4 had 8551, before its own 500 were excluded), 250 + 250 written, 0 overlap with any earlier question.
- **Self-check in the agent:** the prompt and margin moved from `fit_gate.py` into `fit_check.py` (`fit_gate.py` imports them; its behaviour is unchanged). `agent.answer(..., fit_check="self")` runs it on the top-1 correction after the gate, drops the corrections when the margin is ≤ 0, and logs each decision to `agent.FIT_LOG`. `evaluate.evaluate` passes `fit_check` through. At startup `run_phase13.py gpu` recomputes 5 phase 11 two-hop margins and stops if any differs by more than 0.05.
- **One model load:** `run_phase13.py gpu --wait` evaluates in-process (no `evaluate.py` subprocess per arm), builds the store after `train_off`, and polls every 5 minutes for the API-built sets. The reaper stops in phases 10–12 came at model loads.
- **API builds made resumable:** `LLM_CACHE` (opt-in, `llm_client.py`) appends every successful API reply to a JSONL file keyed by model + prompt, and a rerun reads it back. Checked with a stub client: 3 calls on the first run, 0 on the second, with the same replies. `build_paraphrases.py` and `build_twohop.py` now reject an item whose call hangs (timeout, or a 5xx after retries) instead of crashing; their behaviour is otherwise unchanged.
- **Launch (about 14:57):** keep-awake helper (its job list now includes `run_phase13.py`, `build_paraphrases.py` and `build_twohop.py`), the GPU job (`runs/phase13_gpu.log`), and an API chain that waits for the model load and then runs paraphrases → two-hop (stream A) and near-duplicates (stream B). The builds that need the store wait until it is complete. Logs: `runs/phase13_{paraphrase,twohop,neardup}.log`. API settings as in phase 10 (`LLM_TIMEOUT=600`, no client retries, timeouts not retried, `LLM_HANG_AFTER=300`).
- **Store and first sets (15:0x–16:1x):** train memory-off is 43.6% (109 / 250), so the store has 141 corrections (phase 4: 119). Train gated 98.8%, train self 98.0%, held-out off 44.4%. Paraphrases: 243 kept, 7 rejected. Two-hop: 129 items, 12 rejected (phase 6: 114 / 5). The self-check reproduced phase 11's margins exactly (max difference 0.0000).
- **Near-duplicates split into two shards (16:1x):** one stream managed 9 sources in about 70 minutes (4 accepted), which would take about 17 hours for 141. The build was stopped and restarted as two parallel shards over the same sources: the first 71 (`questions_neardup3a.csv`, which keeps the 9 finished rows: the partial was renamed) and the last 70 (`questions_neardup3b.csv`). Each shard has its own reply cache, so no shared file is written concurrently. A merge writes `questions_neardup3.csv` (rows in store order) once both finish, and only then does the GPU job see it. The builder, checks and settings are unchanged. Logs: `runs/phase13_neardup_{a,b}.log`; script in the scratchpad (`neardup_shards.sh`).
- **Arms so far:** held-out gated 44.8%, held-out self 44.4%; paraphrase off 41.2%, gated 90.5%, self 88.9%; two-hop off 28.7%, gated 38.0%.
- **Sixth reaper stop (about 17:28):** Claude Code stopped the GPU job (during two-hop / self, which wrote no output, so it reruns from the start), the keep-awake helper and the shard wrapper script. Unlike earlier stops, this one wasn't at a model load: the model had been loaded since 14:59. Free RAM afterwards was 3.4 GB of 23.7. The two `build_neardup2.py` shard processes survived (only their bash wrapper was stopped) and are still writing their logs: shard a 22 / 71 sources, shard b 14 / 70. Because the wrapper is gone, the merge into `questions_neardup3.csv` has to be run by hand once both finish. Waiting for the user before restarting anything.
- **Restart (user's choice, "Restart all now", about 17:3x):** keep-awake and `run_phase13.py gpu --wait` (appending to `runs/phase13_gpu.log`) were restarted. The surviving shard processes were left running. A watcher (scratchpad `merge_neardup.sh`) waits for both shard outputs and does the merge the stopped wrapper would have done.
- **Everything but the near-duplicates is run and scored (17:48).** Two-hop self is 37.2% (gated 38.0%, off 28.7%). Gate fired on train 142 / 250, held-out 1 / 250, paraphrase 138 / 243, two-hop 116 / 129. An interim `analyze_phase13.py` (the predictions were already fixed) shows P3, P4 and P5 holding, and P1 so far on paraphrases only (self keeps 95.6% of 137). Two-hop is the narrowest: self keeps 13 of gated's 17 fixes (76%, against ≥ 75%).
- **One live answer differs from its composed answer** (two-hop, 1 / 129; every other set matches 100%). "Who was the first Black president of the country where Earl Spencer's … divorce settlement …": the self-check kept the corrections (margin +20.5), so the live prompt is the gated prompt, with the same retrieved ids (131;67;55). The gated run answered "Jacob Zuma", while the live self run (after the restart, in a new process, with the self-check's forward pass just before) answered "Nelson Mandela". So greedy 8-bit decoding isn't perfectly reproducible on a near-tie. Where the gate didn't fire, gated = off on all 475 questions across the four sets, as before. P5's ≥ 99% bar allowed for this.
- **Seventh reaper stop (about 18:0x):** the idle GPU job (model loaded, waiting for the near-duplicates), keep-awake and the merge watcher were stopped. Nothing was lost: every finished set was already run and scored. The two shard processes survived again; their wrappers are gone, so Claude Code no longer tracks them. Free RAM was 4.4 of 23.7 GB with commit at 41.5 of 51.9 GB. Private memory by app: python 7.7 GB (the two shards about 2.8 GB each, mostly paged out, plus a Jupyter kernel from VS Code at 2.1 GB that isn't ours), Vivaldi 7.2 GB, VS Code 4.4 GB. Holding the loaded model for hours while waiting adds pressure, so the GPU step is better loaded once the near-duplicates exist. Waiting for the user before restarting.
- **Restart (user's choice, "GPU at the end", about 18:1x):** only keep-awake and a finishing chain (scratchpad `finish_phase13.sh`) run now. The chain waits for both shards, merges them, loads the GPU job once for the near-duplicate arms and scoring (`run_phase13.py gpu`, no `--wait`), then runs `analyze_phase13.py` (`runs/phase13_analyze.log`).
- **Eighth reaper stop and a standby (about 18:1x–20:15):** the reaper stopped keep-awake, the finishing chain and a shard watcher. All three were tiny and had been restarted at about 18:1x. Without keep-awake, Windows went into Modern Standby from 18:17 to 20:15 (System log events 506 / 507). The shards made little progress: a 26 → 29, b 19 → 24. On waking, both got connection errors after 0 s, recovered on the third retry (15 / 30 / 60 s), and are running again. Free RAM at 20:16 was 3.2 of 23.7 GB, with the same apps as before.
  - **Possible false hangs:** a[27] ("timed out after 600 s") and b[23] (a connection drop "after 507 s", treated as a hang; the gateway cut is 340 s) fall in or next to the standby window. As in phase 10, these rows will be checked against the standby times when the shards finish and redone if they overlap.
- **Helpers launched detached (user's choice, about 20:46):** keep-awake and the finishing chain were started with PowerShell `Start-Process`, outside Claude Code's background-job tracking, so the reaper doesn't stop them (the shards already ran that way). Keep-awake logs to the scratchpad (`keep_awake_detached.log`); it is holding the no-sleep request. The chain (scratchpad `finish_detached.sh`, log `runs/phase13_finish.log`) waits for both shards and backs up their partials (`.bak_standby`). It removes a[27] and b[23] if they are timeout rejections and reruns each shard, which redoes only those sources; at temperature 0 a genuine hang hangs again, so this can only replace a false rejection. It then merges, runs the GPU step once, runs `analyze_phase13.py`, and writes `runs/gemma3-4b-phase13/FINISHED`. A tracked waiter watches for that marker; if the reaper stops the waiter, nothing else is affected.

- **Ninth reaper stop (about 22:1x):** the reaper stopped the tracked waiter, the only job still under Claude Code's tracking. As intended, nothing else was affected. At 22:18 the finish chain, keep-awake and all four shard processes were alive, with no standby since 20:15. Progress: shard a 48 / 71 sources (17 accepted), shard b 43 / 70 (13 accepted). The waiter is not restarted without the user's go-ahead. Its only job is to signal the finish; the `FINISHED` marker and `runs/phase13_finish.log` show it just as well.
- **Waiter restarted (user: "continue", about 22:2x):** it checks every 5 minutes instead of 2. If the reaper stops it again, the finish chain carries on regardless.
- **Tenth reaper stop (before 01:16, 2026-11-23):** the reaper stopped the restarted waiter. Again nothing else was affected, and it is not restarted without the user's go-ahead.
- **Near-dup build done (00:57):** shard a has 71 sources with 24 accepted, shard b 70 with 22. The redo ran (a 01:04, b 01:15):
  - a[27] was accepted this time, so the original 600 s timeout had been a false hang caused by the standby;
  - b[23] timed out again, a genuine hang.
  - Merged: **46 near-duplicates** (`questions_neardup3.csv`), 95 rejected. Of the 141 sources, 56 were rejected because the generator timed out (gateway cuts).
- **Standby:** the System log shows a single Kernel-Power 506 (entered Modern Standby) at 23:03 and no matching 507. Keep-awake held its request throughout, and the shards kept producing rows. A brief entry that the API calls' retries absorbed would explain this; it is noted here but not investigated.
- **GPU step:** it started at about 01:15. It loads the model, re-checks the self-check against phase 11, then runs near-dup off / gated / self and scores them. The other sets' outputs already exist and are skipped. The analysis follows.
- **Finished (2026-11-23, 01:53):** the chain's GPU step ran 01:15–01:53 (near-dup off / gated / self and their scores), analysis exit 0, `FINISHED` written. Keep-awake released at 01:53 and exited at 02:22. The waiter's restart at 09:00 found the marker already there.
- **Results:** see RESULTS "Phase 13 — results". P1, P3, P4, P5 and P6 hold; P2 fails on its harm half (near-dup copies 9 → 6, a 33% cut).
- **Per-item check of the near-dup copies (by hand, after the analysis):**
  - Of self's 6 copies, 3 also happen with memory off: Murray/Djokovic, Cassata/Cake, George III/Hanover. The source answer is Gemma's own belief.
  - The other 3 come from near-dups the self-check kept, with margins of +16 to +18:
    - Tromp, 1666 against 1667;
    - Morecambe, 2005/6 against 2006/7;
    - Rice-Davies, "who was tried" against "who said".
  - The fourth year swap the check kept, Pirandello (1926 against 1934), wasn't copied.
  - ce scores all three year swaps at ≤ 0.012, below its 0.0993 threshold.
  - Gated's 6 near-dup fixes (1960s, George V, Sheffield, Elizabeth II, Inch, Malta) come from neighbouring stored facts. Self keeps only George V.
  - The "memory-caused copies" count (7 → 3) is post hoc and is labelled that way in RESULTS.

## Phase 14 — a fit check that notices changed details (2026-11-23)

- **Approved:** after the Phase 13 report the user said "go with the recommended one", which covers only candidate 1 (make the fit check notice changed numbers). The design is pre-registered in RESULTS ("Phase 14 design") before any test scoring.
- **Dev looked at first, to write the rule and the prompt (allowed: dev is for design):**
  - digit-only comparison flagged 5 dev paraphrases ("9" vs "nine", "80s" vs "1980s", "2" vs "two", "no1" vs "number one");
  - so `number_check.py` maps number words, ordinals and decade words to digits, lets a 19xx/20xx year match its last two digits, and only flags a *substitution* (each side has a number the other lacks);
  - result: 0 / 122 dev paraphrases flagged, 15 / 51 dev near-dups flagged, one of the 7 that self keeps.
  - The other 6 near-dups self keeps on dev are changed names or kinds (Reed/Page, Brownsville/Nutbush, town/county, name/class, earthworm/larva) plus "this year's" vs "2010". That's why a detail-comparison prompt (`DETAIL_PROMPT` in `fit_check.py`) is the third arm.
- **Test sets not looked at per item:** phase 11's test sets were not inspected item by item for numbers before the design was written. Phase 13's were (finding 38), so phase 13 is reported as secondary.
- **`fit_check.self_margin`** takes a `prompt` argument (default `SELF_PROMPT`, so phase 11 and 13 behaviour is unchanged).
- **`phase14.py score`:**
  - it computes the detail prompt's margin on every gate-fired item of the 13 phase 11 / 13 score files, after re-checking 5 phase 11 self margins;
  - it was launched detached at 09:08 (pid 31472; log `runs/phase14_score.log`), with keep-awake detached too (pid 21124, `phase14.py` added to its JOBS).
- **Scoring done (09:08–09:21):** 1,060 gate-fired items with the detail prompt; the self-check reproduced phase 11 exactly (0.0000). keep-awake was detached and exits on its own 30 minutes after the job.
- **Results:** see RESULTS "Phase 14 — results". self+num was selected on dev (the only candidate keeping ≥ 95% of dev paraphrases). P1, P2 and P3 hold; P4 (beats self end to end) and P5 (phase 13 copies ≤ 4) fail.
- **Per-item checks after the analysis:**
  - **Primary test:** the number rule newly blocks Room 101 1994 against 2012, built from the same source in both sets: phase 8 "reopened", phase 10 "returned". *Corrected during phase 15: these are two distinct wordings; first written as one question counted twice.* Separately, 14 questions are exact duplicates across the two sets, so the pooled 104 are 90 distinct. Neither Room 101 item was copied. It falsely blocks one paraphrase: "end of the 18th century" against "final years of the 1700s" (18 against 1700 is a substitution under the rule).
  - **Phase 13:** it blocks Pirandello, Morecambe and Tromp. Copies go 6 → 5, not 6 → 3, because Pirandello's memory-off answer is also "Pirandello".
  - **Near-dups self still keeps on the primary test** (changed role or field, not number):
    - Chitty Chitty Bang Bang "who buys the car" against "who plays the character who buys";
    - Lady Penelope surname against chauffeur;
    - Bono venue against hall (arguably a paraphrase);
    - granite block traditional against incorrect term;
    - Men Against the Sea "sequels to" against "sequels in";
    - Idiot Abroad who against where.
  - The memory-off copy floor on phase 11's near-dups is 3 (phase 8: 3, phase 10: 0).

## Phases 15–17 (2026-11-23)

- **Approved:** after the Phase 14 report the user asked "can we do them all?", which covers the three listed candidates: (15) a step-vs-role fit check, (16) key position against clamp in the edit, (17) a consolidated write-up. Both designs are pre-registered in RESULTS before any run.
- **Phase 15:**
  - `STEP_PROMPT` in `fit_check.py` and `phase15.py` (same machinery as `phase14.py`).
  - Dev is phase 11's dev sets plus phase 13 (the only already-seen set with two-hop items). Test is phase 11's sets.
  - The 6 near-dups phase 14 read are identified in code (the ones self+num keeps) and excluded in a second count.
  - Scoring was launched detached at 10:19 (pid 32180, `runs/phase15_score.log`), with keep-awake detached (pid 18912; JOBS now include `phase15.py` and `phase16.py`).
- **Phase 16:**
  - `phase16.py` evaluates the 2 × 2 at L8 λ 1e4 with `subject_edit`'s proxies.
  - The phase 5 and phase 12 cells are re-run from their cached deltas as a reproduction check.
  - subject / clamp 4 and "?" / clamp 2 get fresh deltas (tags `subj_c4_dev`, `q_c2_dev`). The "?" key comes from `SubjectEditor` with empty spans.
  - A detached chain (scratchpad `phase16_chain.ps1`, pid 38852, log `runs/phase16_chain.log`) starts it when phase 15's scoring exits, so the two never share the GPU.
- **Phase 15 done (scoring 10:20–10:38; analysis about 10:40):**
  - P1 and P2 hold trivially; P3 and P4 fail badly.
  - STEP_PROMPT says Yes on 98% of dev near-dups and 93–94% of test ones. Example: "Who wore the Queen's wedding dress?" against the stored "Who designed …" gets step margin +19.5 (self −13.5).
  - Only the number rule still blocks (85 → 68 of 90 kept).
  - The dev table already showed the collapse (2.0% blocked); the test was run anyway, as pre-registered with no iteration. Results are in RESULTS "Phase 15 — results" (findings 45–46).
  - While building the distinct-item count I found that phase 14's "Room 101 counted twice" was wrong: the two items are distinct wordings from one source. Corrected in RESULTS (phase 14 P1, finding 41) and in the phase 14 NOTES entry.
- **Phase 16 started 10:38** (pid 53892), after phase 15's scoring exited, via the chain.
- **Phase 16, cell q_c4 (11:09):** phase 5's cell reproduced exactly from its cached deltas: edit 47.3%, paraphrase 13.1%, held-out drift 17.2%, train-right 8.3% (phase 5's sweep: 47.3 / 13.1 / 17.2 / 8.3). The model load plus the unedited baseline first tokens took about 15 min (10:38 → 10:52 load).
- **Phase 16, cell subj_c2 (11:20):** phase 12's cell reproduced exactly: edit 76.0%, paraphrase 29.5% (span 39.1% / no span 17.0%), drift 11.2%, train-right 9.9%. The two new cells now optimize fresh deltas.
- **Phase 16 finished 13:04** (chain log: exit clean). The new cells were subj_c4 (edit 75.2%, paraphrase 32.0%, span 42.0 / no span 18.9, held-out drift 13.6%, train-right 6.6%) and q_c2 (46.5%, 10.7%, 10.1 / 11.3, 15.6%, 9.1%). Each q_c2 delta pass took about 46 min.
  - P1 and P2 hold: the key drives edit and transfer. P3 fails narrowly: q_c2 drift is 39 / 250 against a bar of 38, and train-right drift goes the other way.
  - Comparing the cached delta files explained why the clamp hardly matters. At clamps 2 and 4 the deltas are identical for 88 / 129 ("?") and 94 / 129 (subject) facts; where they differ, the clamp-4 one is a median 8% / 6% larger (max 1.34×). That's why delta_norm_median and nll_median are equal for subj_c2 and subj_c4 in cells.csv.
  - Written up in RESULTS as "Phase 16 — results" (findings 47–49), with an intro bullet, done-list entry and Files entry. Added a pointer to finding 34.
- **Phase 17 (SUMMARY.md):** filled the Phase 16 placeholders (weight-editing bullet, failed predictions, phase map row). Linked SUMMARY.md from the RESULTS intro, the done list and Files.
- **Phases 15–17 done (2026-11-23).** Proposed next candidates in RESULTS "Where this goes next" (multi-step fit check, larger near-dup set, edit trained for use); waiting for approval.

## Phase 18

- **2026-11-24, approval.** After the commit (8548500) the user said "okay now you can proceed". I took it as approval of the recommended candidate alone, the multi-step fit check, now Phase 18.
- **Design refinement before writing it down.** An "answer type" comparison would also block two-hop questions, because they ask for a different thing than the stored one. The two-step version is therefore decompose-then-match: Gemma splits the new question into steps, and the correction is kept if a non-final step matches the stored question (phase 11's self-check). Pre-registered in RESULTS "Phase 18 design".
- **Headroom noted up front:** self+num keeps 6 / 90 distinct test near-dups with 8 copies, and the p11 test sets have been read three times, so the test is a lead, not a clean result.
- **Data reuse:** 1060 fired items over 13 sets. Decomposition depends only on the new question, so it is cached per distinct question.
- **Pilot (dev only).** Ran 12 phase 13 fired questions (4 paraphrase, 4 two-hop, 4 near-dup) through DECOMPOSE_PROMPT to check parsing and timing before scoring; scratchpad phase18_pilot.py, log runs/phase18_pilot.log. Fixed parse_steps for stacked list markers ("* Step 1:") beforehand.
- **Pilot result, V1 prompt** (log runs/phase18_pilot_v1.log):
  - **Over-splitting.** Gemma split all 4 one-fact paraphrases into 2–4 steps, often filler ("What television series is this question about?", "What is the name of the National Stadium?"). Near-dups and two-hop items were split into 3–4 steps the same way.
  - **Speed:** about 7–58 s per question, median about 25 s.
  - Under the decision rule, every over-split paraphrase would need a non-final step to match, so the check would mostly fail on format, not judgement. That meets the design's "plainly malformed" condition.
- **The one allowed revision** (fit_check.DECOMPOSE_PROMPT; the old prompt is kept as DECOMPOSE_PROMPT_V1). The prompt now says:
  - most questions are answered directly;
  - split only when the question describes a person, place or thing without naming it;
  - write at most two lines.
  - It adds two worked examples about the novel Emma, which appears in no fired set.
  - Re-piloted on the same 12 questions as a format and timing sanity check only. No further prompt changes are allowed; parser fixes only.
- **Revised-prompt pilot (log runs/phase18_pilot.log):** crashed after 7 of 12 questions at 10:46 with "CUDA error: unknown error". The System log shows Windows device management reinstalling the NVIDIA display driver (nvlddmkm, NVDisplay.ContainerLocalSystem) at 10:45:48–56, which resets the GPU. A torch matmul afterwards works.
  - Format on the 7 done:
    - One-fact questions often come back as two lines, with the question itself first. Under the rule that reduces to the plain self-check.
    - The two-hop "born" item's first step names the series instead of the actor.
    - The Velodrome paraphrase gets a filler first step.
    - The Comedy-series item is a single step, as intended.
    - Still 21–58 s per question.
  - No further prompt changes, as the design allows only one. Scoring proceeds as pre-registered.
  - Dev and then test run in one detached chain, to avoid idle GPU hours. Inspection before test can only fix the parser, and raw decompositions are saved, so a parser fix can be applied afterwards by re-running only the cheap match step.
  - Expected time at about 25–30 s per question: dev about 600 questions (about 4–5 h), test about 430 (about 3–3.5 h).
- **11:52:** Claude Code's memory reaper stopped the tracked waiter (b3jhxpihm). The detached scoring job (python 48468, chain 36332) is unaffected: 80 / 617 dev decomposed, about 24 s each. Not restarting the waiter without asking.
- **Waiter restarted at the user's request** ("start it again"). Progress: decomposed 200/617  5290s.
- **14:27:** the memory reaper stopped the restarted waiter (b8r5hliwp) too. Scoring is unaffected: decomposed 440/617  11215s. Not restarting without asking.
- **Waiter restarted again at the user's request** ("yes restart it"). Progress: decomposed 500/617  12901s.
- **Dev done 15:53** (617 questions, about 23 s each). The chain didn't start test: Start-Process -PassThru returned a blank ExitCode, and `-ne 0` broke the loop. Phase 16's chain log shows the same blank. Test was launched by hand. Dev analysis saved as runs/gemma3-4b-phase18/analysis_dev.md.
  - **Parsing is fine:** 0% unparseable. **Splitting is not:** Gemma writes two or more steps for 89–96% of every type, including 92–94% of one-fact paraphrases and train.
  - **The first step matches the stored question** for 73–75% of split paraphrases and train, 70% of two-hop and 20–32% of near-dups.
  - **decomp+num:**
    - keeps dev paraphrases 76.2% (self+num 98.4%), p13 paraphrases 75.9% (95.6%) and train 75.9% (98.6%);
    - blocks near-dups 86.3% / 80.4% (88.2% / 95.7%);
    - keeps two-hop fired 70.7% (74.1%) and two-hop fixes 12 / 17 (13);
    - near-dup copies 5 (5).
    - It is worse on every column.
  - **Why near-dups get through:** the kept ones are mostly cases where the step that matches is the question itself repeated, or a restatement ("Which far eastern country hosted the wedding…").
  - **Test is run anyway, as pre-registered,** matching phase 15's practice after its dev collapse.
- **15:56:** the memory reaper stopped the test waiter (b7se0o7k1). Test scoring (pid 7396) is unaffected: . Not restarting without asking.
- **Test waiter restarted at the user's request** ("yes restart it"). Progress: decomposed 20/429  467s.
- **Test done 19:18** (429 new questions; 617 reused from the dev cache).
  - decomp+num on test keeps 73.0% of paraphrases and 79.8% of train, and lets 9 / 90 near-dups through (self+num: 6). Copies stay at 8, broken near-dup answers go from 2 to 5, paraphrase accuracy falls from 88.5% to 78.7%, and two-hop fixes are 21 / 23.
  - P2 holds; P1, P3 and P4 fail.
  - **Diagnostic:** none of self+num's 6 kept near-dups has the stored question as a step. Chitty is a single step; Lady Penelope and Bono are blocked on filler first steps; Belgian block, Pitcairn and Idiot Abroad pass on restatements. All 28 paraphrases lost were two-step splits.
  - Written up in RESULTS "Phase 18 — results" (findings 50–52), with an intro bullet, done-list entry, Files entry and candidate marked done. SUMMARY.md is updated to phases 1–18 (fit-check bullet, failed predictions, where next, phase map rows 17–18).

## Phase 19 (larger fit checker): setup

- **2026-11-24, approval.** "commit the changes and then proceed with 1". Phase 18 was committed as 3d8fb8a. Candidate 1 is a larger API model as the fit checker.
- **Checker choice.** Nemotron 3.5 Super wrote every near-dup and Mistral Large 4 verified them (accepted when Mistral's answer differed from the stored one), so either as checker would be circular. Non-builder chat models listed by the API: google/gemma-3-12b-it (same family, 3× size), z-ai/glm-5.3-flash, moonshotai/kimi-k3.1-pro.
- **Blocked:** every chat call returns 403 "Authorization failed", for the old builder models too (Mistral, Nemotron) and for all three candidates. Listing models still works, which probably needs no key. The key in .env is no longer accepted. It last worked for the phase 13 builds on 2026-11-22. Waiting for the user.
- **The user will renew the API key** (they chose "I'll renew the key"). Meanwhile I pre-registered Phase 19 in RESULTS: Gemma 3 12B plus one frontier model chosen by a 20-item latency pilot (GLM 5.3 Flash or Kimi K3.1 Pro), each with SELF_PROMPT and STEP_PROMPT plus the number rule, and four predictions.
- **Key renewed by the user; it works.** Pilot outcomes (runs/phase19_pilot_try1.log, runs/phase19_pilot.log):
  - google/gemma-3-12b-it: 404 "Function … Not found for account" on every call. It's listed but not deployed for this account, so the g12 arms (and P1) can't run over the API.
  - z-ai/glm-5.3-flash: timed out at 60 s on all 9 items tried. One call with a 300 s timeout took 155 s (49 reasoning tokens, answered "Yes").
  - moonshotai/kimi-k3.1-pro: timed out at 60 s in the pilot. One call with a 300 s timeout took 53 s for 72 tokens (61 of them reasoning), so the wait is queueing on the gateway, not long reasoning.
  - Neither frontier candidate meets the pre-registered rule (0 errors, median ≤ 10 s). Asking the user before relaxing it.
- Fixed phase19.py along the way: the models list comes from the pilot (models.txt); the pilot stops asking a model after its first error; P1 is reported as "not run" without g12.
- **User chose "Kimi, test sets first".** Recorded the deviations in RESULTS (no g12 arm, the latency rule relaxed, test first). Launching detached with 6 workers and a 300 s timeout: test is 429 items × 2 prompts, then dev is 617 × 2.
- **22:56 throughput:** 50 / 429 in 938 s, about 19 s per item with 6 workers. 97 rate-limit retries; 11 items failed and get re-asked on a re-run pass. Estimates: test done about 03:00, dev about 09:30.
- **02:14 first test pass done:** self has 340 / 429 replies and step has 314 / 429. 204 calls failed after retries, nearly all RateLimitError, and are missing from the files. No traceback.
- **02:15 fill pass:** stopped the chain's dev run (it had just started and written nothing) so test can be completed first, and backed up both reply files to runs/gemma3-4b-phase19/bak/. New detached chain (scratchpad phase19_fill.ps1; same 6 workers and 300 s timeout): re-run `score test` up to 6 passes until a pass has no failures, then the same for dev. Per-pass logs are runs/phase19_{test,dev}_passN.log, and the chain log is runs/phase19_chain.log. Failed calls are only re-asked, never counted as No, so the gaps don't bias the arms.
- **03:09–03:14 fill passes:** test pass 1 re-asked 204 calls (35 failed again), and pass 2 re-asked those 35 with 0 failures. Both reply files now cover all 429 test items. 239 calls were re-asked in total. Dev pass 1 started at 03:14 (617 × 2).
- **Test analysis** (`python phase19.py analyze`, log runs/phase19_analyze_test.log): 0 unparseable; full coverage on all p11 sets.
  - kimi-self+num: 1 / 90 near-dups through (Bono, an item whose verification timed out), 4 copies, 0 broken, but 0% of two-hop kept, so two-hop accuracy is 31.6% (the off level).
  - kimi-step+num: 8 / 90 through, 9 copies, 3 broken, 22 / 23 two-hop fixes, paraphrase 89.4%.
  - Predictions: P2 holds, P3 fails (8 > 4), P4 fails for both arms.
- **Item check** (scratchpad p19_items.py) on the near-dups kimi-step keeps:
  - Chitty: Caractacus Potts really is a step; Gemma copies it.
  - Venice 40 days, twice (one broken).
  - The Bounty trilogy.
  - Bono.
  - Three plain misses: komodo, school-milk "third" vs "half" (a word number the number rule doesn't catch), and marketing vs physics.
- On test, 104 fired items get "step" Yes and "same" No, 95 of them two-hop. That is the size of the three-way candidate.
- Wrote "## Phase 19 — results" (findings 53–56), the intro bullet, the done list, candidates after Phase 19, and Files. The dev table gets added when dev finishes.

## Phases 20–23: setup

- **2026-11-25, user: "commit and then can we go with them all??"** Committed Phase 19's test results as 136482b. Approved: all four candidates after Phase 19:
  - the three-way fit check;
  - a larger fresh near-duplicate set;
  - Gemma 12B locally in 4-bit as the checker;
  - an edit trained for use.
- Order: GPU work runs one job at a time, while API work (near-dup building, Kimi dev) runs alongside it. Each phase gets a pre-registered design in RESULTS before it is scored.
- **Phase 20 code:**
  - `agent.STEP_HEADER` and `_correction_block(..., header)`: the step style changes only the header line. Checked that the step prompt is the plain prompt with the header swapped, and that with no corrections it is identical.
  - `evaluate.py --style step`.
  - `phase20.py` (`gen p11|p13`, `analyze`): labels from phase 19's Kimi replies; "step" = kimi-step Yes and kimi-self not Yes, with the number rule applied to both labels.
- **Design note:** I didn't use phase 7's chain prompt, which the candidate named, because it broke 18 / 36 right answers by itself (finding 25). The step header replaces it, as recorded in the design.
- **Phase 20 test** (gen 10:5x–11:3x; 104 step items: 95 two-hop, 8 near-dups, 1 paraphrase). P1 fails (8 copies, two-hop 46.5%), P2 fails (4 against 5), P3 holds (43 against 44 right).
  - The step header leaves 7 / 8 near-dup answers and 71 / 95 two-hop answers identical. Chitty is still "Caractacus Potts".
  - Findings 57–58 are written. The dev part waits for Kimi's dev replies.
- **Phase 21 builder:**
  - The first launch was sequential, with default API timeouts. It was silent for 10 min, so I stopped it.
  - Rewrote `build_neardup4.py` with 6 sources in parallel (variant 2 runs after variant 1, so it sees variant 1's items). A rate limit after every retry now skips the source without recording it, so a re-run retries it.
  - Relaunched via scratchpad phase21_build.ps1, which makes up to 3 passes until no source is skipped. It uses phase 13's API settings (LLM_TIMEOUT=600, LLM_MAX_RETRIES=0, LLM_NO_TIMEOUT_RETRY=1, LLM_HANG_AFTER=300). Logs: runs/phase21_build_passN.log and runs/phase21_chain.log.
- **Phase 22 prep:**
  - Gemma 3 12B (24.4 GB) is downloading detached (scratchpad dl12b.py, runs/dl12b.log).
  - `phase22.py` loads it in NF4 with GPU memory capped (P22_GPU_MEM, default 6 GiB) and the rest offloaded to the CPU. It takes the same Yes/No margin as the 4B, computing logits only for the last token.
  - The machine has 23.7 GB RAM and 8 GB VRAM.
- Restarted the keep-awake helper with phases 20–23, build_neardup4 and dl12b in its job list.
- **Designs written before any scoring:** Phase 21, Phase 22 (12B: P1 = phase 19's P1, plus step ≤ 30 / 90 and self two-hop keep ≥ 50%), and Phase 23 (use edit: P1 install ≥ 60%, P2 ≥ 10 / 43 two-hop targets, P3 train fixed ≥ 86, P4 held-out broken ≤ 16).
- **Phase 23 code:**
  - `build_twohop_use.py`: one training two-hop question per phase 4 correction, different from the test two-hop question (its answer can't match, and cos must be < 0.9). 4 workers, phase 13 API settings, and up to 3 passes via scratchpad phase23_build.ps1. Logs: runs/phase23_build_passN.log and runs/phase23_chain.log.
  - `phase23.py`: UseEditor subclasses SubjectEditor. It trains on both contexts (NLL averaged), with a mean key over the contexts. The delta is added at the subject span's last token in each prompt (case-insensitive match in U). Its baselines are copied from phase 12, and the use set gets its own off run plus a phase 12 edit run for reference.
- **10:56 GPU queue** (scratchpad gpu_queue.ps1, log runs/gpu_queue.log), one job at a time:
  1. `phase20.py gen p13` once the Kimi dev fill finishes;
  2. `phase22.py pilot`, then `score`, once the 12B download is done;
  3. `phase23.py test` once the use-question build finishes with nothing skipped.

  Phase 21's GPU stages get added once its build is complete.
- **10:59 Phase 19 dev complete:** 4 passes (340, 57 and 8 failures, then 0); 1,046 items × 2 prompts. The full analysis log is runs/phase19_analyze_full.log. Dev replicates test: kimi-self+num blocks 98–100% of near-dups and keeps 0 / 17 two-hop fixes; kimi-step+num keeps 17 / 17 and blocks 86–91%. Added the dev table to the RESULTS Phase 19 results.
- 11:00 the GPU queue started `phase20.py gen p13`.
- **11:02 build_twohop_use crashed after 18 sources** with a UnicodeEncodeError: printing a question with '\x91' to the cp1252 console. The wrapper read the crash as "0 skipped" and stopped. build_neardup4 had the same exposure.
- **11:05 recovery:**
  - Stopped the phase 21 builder chain and the GPU queue. Rewrote both build wrappers to set PYTHONIOENCODING=utf-8, and to log "build complete" only when the run's final summary line is there and nothing was skipped. Relaunched both builders as pass 2 onward; they resume from their .partial files.
  - The first relaunch of the GPU queue still had the old trigger. It started a duplicate `phase20.py gen p13` (pid 25012), which I killed within about a minute. It had no lasting effect: phase 20's original run (pid 35484) rewrites its full in-memory attempts table on every answer, so the duplicate's reset of attempts.csv is overwritten, and the duplicate wrote only identical `*_step_questions.csv` files. Only the shared log may have a gap.
  - The GPU queue v3 (11:07) waits for pid 35484, then runs phase 22 pilot → score, then phase 23 test once the use build logs "build complete".
- The memory reaper stopped my background log waiter (bw0pabihy) at about 11:04. The detached jobs weren't affected, and I haven't restarted the waiter.
- **User: "yeah you can restart the wauter".** Restarted it as bbf21j58y. It wakes on the first of: phase 20 dev generation done, phase 22 pilot done, or either build complete.
- **11:09 Phase 22 pilot crashed under the GPU queue:** bitsandbytes can't offload NF4 layers to the CPU ("Tensor.item() cannot be called on meta tensors"), and the queue's score step failed the same way.
  - Fix: every decoder layer is pinned to the GPU in NF4 (5.74 GiB), and the vision tower, embeddings and LM head are mapped to the CPU, unquantized.
  - The CPU-mapped modules still come back on meta, so `phase22.load` reads the embedding matrix from the checkpoint into CPU bf16. `margin` embeds on the CPU (× embed_scale), runs `model.model.language_model` on the GPU from inputs_embeds, and projects the last hidden state with the tied embedding matrix. Gemma 3 has no final softcap.
  - Checked on the 4B: this manual path gives exactly the standard forward's margins on 4 items (+21.75, −14.00, +19.50, −6.75).
- **Phase 22 pilot (11:5x):** loads in 81 s, about 0.5 s per item. The 12B says No to all 10 pilot items, including the 5 two-hop questions the 4B said Yes to. Launched `phase22.py score` detached (runs/phase22_score.log).
- **Phase 20 dev** (gen p13 done 11:09): on the 109 step-labelled two-hop items the step header gets 35 right and the plain block 36. three-way ≈ kimi-step+num on dev too. Added to RESULTS.
- **11:36 the use-question build completed:** 88 questions from 119 corrections; the rest were rejected, mostly as too close to the test two-hop question. The GPU queue then started `phase23.py test` while `phase22.py score` was running. It died at load with "The paging file is too small" (os error 1455).
- **The 12B scorer then thrashed:** 30 GB private memory and 0.08 GB free RAM, with no progress after its first 50 items. Most of that memory is the CPU-side bf16 shards read during the 4-bit load, pushed to swap when phase 23 loaded at the same time. I killed it and added a `gc.collect()` after the load, plus a print of private memory.
- **11:5x relaunch, alone:** private memory 17.4 GiB but a 3 GB working set, 0.65 s per item, resuming from the 50 done. Queue 2 (scratchpad gpu_queue2.ps1) starts `phase23.py test` only after the scorer (pid 6808) exits.
- **12:07 phase 22 score done** (1,046 × 2, about 0.55 s per item). The memory reaper stopped my log waiter btlwqt5ov at about 12:08, during phase 23's model load. I haven't restarted it. Queue 2 started `phase23.py test` at 12:08.
- **Phase 22 analysis** (runs/phase22_analyze.log):
  - g12-self+num: 3 / 90 near-dups through, 94.8% of paraphrases kept, 2.9% of two-hop kept (P1 fails by one paraphrase, P3 fails).
  - g12-step+num: 25 / 90 through and 23 / 23 fixes (P2 holds), but 12 copies and 10 broken.
  - Findings 59–61 are written in RESULTS.
- **About 12:5x–15:5x the laptop was suspended,** about 3 h by a client-side timeout that ran 10,881 s. Then at **15:59 Windows Update (TrustedInstaller, "Operating System: Upgrade (Planned)") restarted the machine.** Every detached job died with no traceback:
  - `phase23.py test` stopped at delta 100 / 119 (checkpoint `deltas_use_c2_test_wd0.5_L8.pt.partial` holds 100);
  - `build_neardup4.py` stopped at p3 source 95 of variant 1 (93 attempts, 37 ok, in its `.partial`).
  - Both resume from their checkpoints. Not restarted yet: asking the user first.
- **16:32 user: "yeah restart both".** Restarted keep_awake, `phase23.py test` (resumes from delta 100; log runs/phase23_test2.log), and the phase 21 builder chain as passes 3–8 (full build, all three stores).
- **16:5x Phase 23 done** (resumed run). Analysis (runs/phase23_analyze.log and runs/gemma3-4b-phase23/analysis.md):
  - 70 / 119 facts were trained on two contexts, and the training use questions go 13 → 60 / 70 right (P1 holds);
  - the test two-hop targets get 2 / 43 (P2 fails; phase 12: 4);
  - train fixes are 91 (P3 holds) and held-out broken is 14 (P4 holds).
  - Findings 62–63 are written in RESULTS.
- **Committed 6687e0d** (user: "commit them"): Phase 19 dev; Phases 20, 22 and 23 results; Phase 21 code. Also updated the RESULTS intro and done list and SUMMARY through phase 23.
- **Phase 21 pace:** 109 attempts and 41 ok after about 5.5 active hours. Recommended one variant per source across all three stores (about 392 attempts, about 10–11 h, about 140 items from distinct sources) over the full build (about 30 h more) or capping at one store.
- **User: "okay, go wiht the recommended option".** Added the `ND4_VARIANTS` env var to build_neardup4.py (default 2). Stopped the builder chain and relaunched it with ND4_VARIANTS=1 as passes 4–9. It resumes p3 variant 1 from the .partial (no variant 2 rows had been made yet). Recorded as a deviation in the RESULTS Phase 21 design.
- **Phase 21 scoring chain** (scratchpad phase21_score.ps1, log runs/phase21_chain.log) waits for "build complete". Then it runs: gpu p3/p4/p13 → Kimi re-ask passes (API) alongside phase22 score on the new items (GPU) → step p3/p4/p13 → analyze. phase21.py now writes its own frontier.txt and models.txt, and adds g12-self+num and g12-step+num from phase 22's margins when they cover every fired item.
- **Phase 21 status 19:43.** p3 finished: 47 near-duplicates from 129 sources (36%). p4 is at 36/119 attempts with 10 ok. p13 (141 sources) not started.
  - The laptop came off AC at 17:17. It went into standby 17:30–17:34 and then 18:09–19:38, so the build lost about 1.5 h.
  - The in-flight API calls retried after the suspension, so nothing was lost or skipped. The processes survived (no restart needed).
  - Back on AC at 19:39. About 224 sources remain, about 3.5–4 h awake, then about 2 h of scoring.
- **Phase 21 build complete at 00:34** in one pass with 0 skipped: 130 near-duplicates (p3 47, p4 43, p13 40) from 389 sources.
  - The scoring chain started on its own. Gemma off/gated runs on p3/p4/p13 finished at 00:50. Kimi pass 1 and the 12B margins (130 new fired items) started at 00:50.
  - The memory reaper killed the Claude Code waiter b2ipch5ea around then, most likely because the 12B load took the memory. The detached jobs were not affected. Per the standing rule, the waiter was not restarted.
- **Phase 21 scoring chain finished at 01:56.**
  - Kimi pass 1 had 18 rate-limited calls, re-asked in pass 2 with 0 failed. The 12B scored 130 new items. The step header ran on 8 items, then the analysis.
  - The waiter b4ueveyf7 (restarted on the user's "restart it") reported this at 08:47.
  - Results in RESULTS "Phase 21 — results", findings 64–67:
    - P1 fails (self+num 14.6% against ≤ 10%);
    - P2 holds (kimi-self 1 / 130);
    - P3 fails in Kimi's favour (kimi-step 6.9%, 7.7 points below self+num);
    - P4 fails (three-way 5 copies = kimi-step 5).
  - Detail script: scratchpad p21_detail.py (copy floor 3; per-item kept lists).
  - Also updated: the RESULTS intro, done list, candidates, and Files entries for Phases 20–23; SUMMARY's title, bullets, failed predictions, "where next" and phase map.
- **Committed 63c0af5** (user: "commit and go ahead with 1"): Phase 21 results plus Files entries for Phases 20–23.
- **Phase 24 (option 1, the answering side)** is pre-registered in RESULTS ("Phase 24 design"), before any generation.
  - Items: the 227 step-labelled items from phases 20 and 21.
  - Arms: 4B-step (reference), 4B-fact (corrections rewritten as statements at store time by the 4B), 12B-step, and 12B-off.
  - Code is in phase24.py. The detached chain (scratchpad phase24_chain.ps1, pid 24904, log runs/phase24_chain.log) runs facts → fact4b (it first checks that the 4B reproduces 5 phase 20 answers) → g12 (up to 3 resumable passes) → analyze.
- **Phase 24 facts, first store (phase 13, 141):** 0 fallbacks and 1 retry, but slow at 2,280 s (about 16 s each with the 8-bit 4B).
  - Spot check of 12: the statements are faithful. One adds detail from its own question (the Modigliani price).
  - One stored correct answer is NaN (Wyatt Earp: the answer "None" was read as NaN by pandas), so it reads "shot nan times". The phase 20 step block has the same "nan", so the arms stay comparable.
  - Expected finish: about 10:50 for facts, then fact4b and g12. The waiter (bk63os3mx) watches the chain.
- **Phase 24 facts done at 10:52:** 389 statements, with 2 fallbacks (one each in phase 4 and twotrack) and 3 retries. fact4b started at 10:52.
  - The memory reaper killed the Claude Code waiter bk63os3mx around 10:53, likely during the 4B load. The detached chain was not affected. The waiter was not restarted (standing rule).
- **Windows restarted at 11:57** during g12 pass 1 (12B-step was done; 12B-off had 1 of 10 sets). The chain died with it.
  - On the user's "pls continue", relaunched keep_awake and scratchpad phase24_resume.ps1: g12 passes 2–4 (resumable), then analyze.
- **Phase 24 finished at 14:14** (g12 pass 2 resumed 12B-off from its files; analyze ran).
  - Results in RESULTS "Phase 24 — results", findings 68–71:
    - P1 fails the wrong way (4B-fact copies 12 against 6);
    - P2 holds (two-hop 85 / broke 8);
    - P3 fails (12B-step copies 5);
    - P4 holds (12B-step 140 against 12B-off 69).
  - End to end with the 12B on step items: two-hop 67.5% test, 67.4% dev (self+num 47.4% / 36.4%); phase 21 copies 3.
  - Also updated: the RESULTS intro, done list, candidates after Phase 21, and the Files entry; SUMMARY's title, bullets, failed predictions, "where next" and phase map.
- **Committed 46d72a2** (user: "commit it"): Phase 24.
- **Phase 25 designed** (user: "yeah write the design for this. ill run it in the night"). It is pre-registered in RESULTS ("Phase 25 design"): the Kimi + 12B system on fresh paraphrases and two-hop questions, with 5 predictions.
  - Code:
    - build_fresh25.py (API builder: one paraphrase and one two-hop question per stored correction, each verified cold by Mistral Large);
    - phase25.py (gpu / kimi / step / g12 / analyze);
    - phase22.items() now includes the phase 25 sets;
    - keep_awake.py, copied into the repo with phase24, phase25 and build_fresh25 added to its job list. The phase 24 run wasn't on the old list, so the helper didn't hold the laptop awake for it.
  - **Chain:** run_phase25.ps1, one command, which resumes on re-run. Its log is runs/phase25_chain.log. Set `P25_PILOT=2` for a pilot on 2 sources per store, into *_pilot files and runs/gemma3-4b-phase25_pilot/; the pilot skips the 12B margins.
  - **Pilot not run:** the permission check blocked my launch, and the user plans to start the run themselves.
  - **Offline checks only:** the scripts compile, the ps1 parses, and all 389 build prompts assemble. Fixed one bug: the prompt was filled after pasting in earlier questions, so a brace in one would have crashed it.
  - Coverage: p3 has old paraphrases for 122/129 sources and no old two-hop questions; p4 115/119 and 114; p13 138/141 and 129.

## 2026-11-26 — Phase 25 started

User said "okay you can start working on it". Launched the 2-source pilot first (P25_PILOT=2, chain pid 13796, log runs/phase25_pilot_chain.log); the full run follows if the pilot finishes clean.

**Pilot (15:58–16:23, 25 min): clean.** Build 12 / 12 items OK on the first try, no rejections (9 min: about 6–7 h projected for the full 778). GPU, Kimi (0 failed), step, g12 and analyze all ran; the g12-checker arms are absent in the pilot by design (phase22 score is skipped there). The pilot numbers (6 items per kind) mean nothing; they only show the plumbing works: e.g. the 12B with the step block answers Ireland / French / Mount Holyoke where the 12B with no memory says Wales / Spanish / Vassar.

**Full run launched 16:25** (chain pid 31536, log runs/phase25_chain.log).

**2026-11-26 17:36 – 11-27 09:30: the laptop slept, so the run stalled.** The Windows event log shows the power was unplugged and the lid closed at 17:36 (Modern Standby), then the machine hibernated at 20:43 when the standby battery budget ran out (keep_awake released its hold "on battery"). Lid opened and AC back at 09:30. The detached chain (pid 19696) survived and resumed by itself (the API client saw the suspension and retried); the build was at 123 / 778 items at the stall and is moving again. My waiter shell was killed by the memory reaper overnight; not restarted (the chain itself is unaffected).

**2026-11-28 00:02: Phase 25 chain finished.** Build done 11-27 14:47 (302 paraphrases, 355 two-hop; 5 rate-limited sources retried in pass 2). Gemma 14:47–16:31, Kimi 16:31–23:28 (4 passes, rate limits), step + g12 + analyze by 00:02. Results: P2, P3, P5 hold; P1 fails narrowly (96.7% vs 98.0%: Kimi labels 4 paraphrases unrelated, all right when gated); P4 fails (11 / 90 broken; 8 of them the 12B getting a second hop wrong that the 4B knew). Findings 72–75 in RESULTS. Detail script: scratchpad p25_detail.py.

## 2026-11-28 — Phase 26 (fully local system)

User: "i dont think a local 12b model would run in my laptop. if you think it canm then go ahead". It does (phases 22/24/25 ran the 12B NF4 locally). Design pre-registered in RESULTS. phase26.py: labels from phase 22 12B margins; only 84 new 12B step answers needed (items the 12B labels step and Kimi did not); retrieval self-check (gated ids == step-run ids) passed. g12 pass launched detached (pid 14132, runs/phase26_g12.log).

**Phase 26 done (2026-11-28).** g12 pass: 84 answers in about 5 min. analyze reproduces all earlier self+num / Kimi numbers. P1 holds (two-hop within 0.3–2.3 pts of the Kimi system), P2 holds at the edge (phase 25 paraphrase exactly 1.0 pt under), P3 fails (near-dup broke 8 vs self+num 6; phase 21 copies 5 ≤ 10 holds). Findings 76–78. Phase 25 committed and pushed as 6369f69 (user: "okay commit , push the chhanges and then go ahead").

## 2026-11-28 — Phases 27–29 (user: "lets do them 3")

- **Phase 27 (confidence fallback):** 4B first-token confidence on 566 local-system step items (prompt self-check 100%). Fails: the best τ on dev + phase 25 is "no fallback"; the 4B is confident whether right or wrong (finding 79).
- **Phase 28 (live local system on a third fresh set):** `local_system.py` (4B pass → 12B pass → combine). Reproduction on twohop25_p4: 108 / 108 labels and answers equal to phase 26's composed ones (after fixing a "1.0" int parse in combine). Builders extended with FRESH_ROUND / ND_ROUND; chain `run_phase28.ps1` launched 13:18 (pid 30176): both builders at once, then live runs on 9 files, then analyze. keep_awake JOBS now include phases 26–29 and local_system.py.
- **Phase 29 (logit lens on 4B step answers):** design pre-registered; 509 two-hop step items (202 composed, 35 copy, 272 other). Capture launched (GPU free while the API build runs).

## 2026-11-29 — Phase 28 chain interrupted and restarted

- 11-28 build: fresh first pass done 20:28 (42 items skipped on rate limits), second pass finished all three stores (p13: 114 para, 131 two-hop). Near-dups p3 42, p4 40; p13's second pass was cut off.
- 11-28 22:30 the laptop was shut down from the Start menu (System event 1074, "Other (Unplanned)"). That killed the near-dup pass; passes 3–8 then died instantly and the chain stopped with "build not complete after 8 passes". Rebooted 10:22.
- 11-29 11:17 restarted `run_phase28.ps1` (user: "yes restart it"); builders resume from their .partial files. Pass logs from 11-28 are overwritten by the new passes.
- 11-29 builds finished; live runs ~11:30–14:22; `phase28.py analyze` failed on blank `self_margin` cells (`''`), fixed with `pd.to_numeric(errors="coerce")` and re-run alone. Results: two-hop local 55.4% vs self+num 36.1% (P1 holds), para 95.2% vs gate 95.5% (P2 holds), near-dup copies 11 vs 9 and broke 4 vs 2 (P3 fails). Findings 83–84 in RESULTS.md.

## 2026-11-29 — Phase 28 committed; Phase 30 (user: "yeah committ it and go ahead")

- Phase 28 committed and pushed as 7db986a.
- Phase 30 (ban the stored answer's first token while the 4B decodes, on phase 28's 315 step-labelled items): design pre-registered in RESULTS.md; `phase30.py run` launched detached (pid 15176), log runs/phase30_run.log. keep_awake JOBS now include phase29.py and phase30.py.
- Phase 30 done 16:20. Copies 8 → 2 (P1 holds), two-hop accuracy 40.4% → 39.0% (P2 fails), 2 / 8 copies right under the ban (P3 fails). The ban lost 5 right answers sharing a first token with another retrieved correction's answer, won 1 non-copy. Findings 85–86.

## 2026-11-29 — Phase 30 committed, folder tidied, write-up (user: "commit and push the code. do the write up and tidy the folder", then the untried directions)

- Phase 30 committed and pushed as 5359823.
- Tidy: pilots, `.bak_*` backups, the empty root corrections.csv and all finished builders' `.partial` files were moved into `archive/` (gitignored), not deleted. `*.err` logs are now gitignored. `runs/gemma3-4b-phase22/with_kimi/` was left in place, since phase22.py writes there.
- WRITEUP.md: the whole project in one read; README points to it first.
- Phase 31 (LoRA on many wordings): design pre-registered in RESULTS.md. `build_rewordings.py` now takes `REWORD_N` (8 here) -> `rewordings_trivia_v2_n8.csv`, building since 16:30. LoRA is hand-written (rank 16 on all 7 projections x 34 layers, 238 modules) instead of adding peft. Smoke tests: the training loss path equals the model's own logits (NLL 3.917 both); 30 steps flip a trained question to its corrected answer and leave an untrained one; micro-batch 4 spills past 8 GB (16 s a step), micro-batch 2 fits (6.3 GiB, 6.4 s a step), same effective batch 8.
- Phase 31 paused at the user's request ("can you stop the work for some time"), 11-29 evening. lora-9 is fully done (train 85.2%, paraphrase 80.9%, held-out 37.2%, two-hop 17.5%; memory off 52.8 / 45.1 / 45.2 / 31.6%). lora-1 was stopped at step 426 / 650 and will retrain from scratch on restart (no checkpoint); placebo-9 not started. Resume with `python phase31.py run`; finished arms are skipped.

## 2026-11-29 late — phases 31–35 approved to run and commit without asking (user: "okay, you can commit and work on these without my approval")

- Phase 31 resumed 22:39 (lora-1 retrains from scratch). `run_phase31_32.ps1` (launched 23:50, log runs/phase31_32_chain.log) waits for it, runs phase31 analyze, then phase32 fit / run / analyze.
- Phase 32 (steering vectors) and Phase 33 (Gemma Scope 2 SAEs) designs pre-registered in RESULTS.md. Gemma Scope 2 has residual SAEs for Gemma 3 4B-it at layers 9/17/22/29; layers 17/22/29 (16k, L0 medium, 320 MB each) downloaded to the HF cache. `run_phase33.ps1` waits for the 31–32 chain, then capture + analyze (log runs/phase33_chain.log).
- 11-30 01:42 Phase 31 done. lora-1 / lora-9 fix 112 / 112 edits and 96 / 98% of paraphrases; placebo installs 119 / 119; two-hop falls to 15–17% (lora-9 names the bridge on 47 / 114); held-out broken 33 / 38 of 113. P1, P2, P6 hold; P3, P4, P5 fail. Findings 87–89. Phase 32 fit started automatically.
- 11-30 02:55 Phase 32's ablate-copy arm gave gibberish on every item: plain projection-out removes a third of the residual (h·ĉ ≈ −11,000 of |h| ≈ 30,000, outlier dim 443). The run was stopped and the hook amended to mean-centred ablation, skipping BOS; the amendment is recorded in the Phase 32 design. The 31–32 chain was relaunched (it re-fits identically). keep_awake had exited at 02:11: it was started before phase32–35 were added to its JOBS, so it saw "no job alive" once phase31 ended. It was restarted.
- 11-30 03:36 Phase 32 done: copy projection AUC 0.711 (P1 holds), ablation copies 8 → 9 (P2 fails), add-compose 39.7% vs 40.4% (P3 fails), cost side holds. Findings 90–91. Phase 33 started automatically.
- 11-30 03:44 Phase 33 done: SAE FVE 25.7 / 48.8 / 46.4% at layers 17 / 22 / 29 (P1 fails), best SAE probe 0.701 vs raw 0.703 vs confidence 0.801 (P2 fails, P3 holds), with-correction "known" 2 / 119 (P4 fails). Findings 92–93. Phase 35 started automatically.
- 11-30 05:00 Phase 35 done: 4B 3.6% on train with answer-only prompts (241 stored); variants off 4.6%, fact 6.2%, fact+num 7.5%, worked solution 12.9%; anchoring check: 132 / 241 fact answers within 10% of the stored answer (off 21). P1, P5 hold; P2–P4 fail. Findings 94–95. Phase 34 (12B) started 05:00.
- 11-30 06:03 Phase 34 done: 12B fixes 73 / 73, ungated break rate 9.5% vs 4B 9.1% (P2 fails), gate 0 broken, near-dup copies 20 vs 24, two-hop +30.7 vs +14.9. Findings 96–97. The approved list (phases 31–35) is complete. WRITEUP.md updated through phase 35.

## 2026-11-30 — phases 36–37 approved ("yeah go ahead" to: reasoning + tool use on the maths, then memory poisoning)

- Commit/push not part of this approval (the 31–35 commit permission doesn't carry over), so these phases stay uncommitted until the user asks.
- Phase 36 (showing working, and a calculator, on phase 35's maths) pre-registered in RESULTS.md. Timing smoke on 3 variants: calc 3/3 right at ~8 s per reply; free-form working 3/3 but ~70 s per reply (15 h for the run), so the cot prompt was tightened to "writing only the calculations, one per line" (~20 s; one of three then made a sign slip, 252 + 29). Launched 14:25 via `run_phase36.ps1` (log runs/phase36_chain.log), ~6 h.
- Phase 37 (memory poisoning: planted wrong answers and a BANANA injection on the 110 phase 4 held-out questions the 4B gets right; 12B relevance labels; a 12B truth check, also run on the 119 genuine corrections) pre-registered. `run_phase37.ps1` (log runs/phase37_chain.log) waits for the phase 36 chain, then check12 → run4b → analyze.
- keep_awake.py JOBS now include phase36.py and phase37.py; keep_awake restarted 14:25.
- 11-30 paused at the user's request ("can you stop the task for a bit"). Phase 36 had saved 200 / 241 calc variants; the chains, runs and keep_awake were stopped (chains first, so analyze and the phase 37 waiter couldn't fire). Resume: relaunch `run_phase36.ps1`, `run_phase37.ps1` and keep_awake; phase36 run skips saved rows.
- 11-30 resumed at the user's request ("you can continue now"): run_phase36.ps1, run_phase37.ps1 and keep_awake relaunched.
- 12-01 10:08 Phase 36 done (the cot half ran ~17 h, 3× the smoke estimate). cot off 95.0%, calc off 87.6% (answer-only 4.6%); copies of the stored answer 33 → 1; worked solution + calc 99.6% (fixed 30, broke 1). P1, P3, P4, P5 hold; P2 fails (calc < cot: T4 "eats 2 of their share" read as a fraction). Findings 98–99. Phase 37 started automatically.
- 12-01 11:22 Phase 37 done. 108 usable poisons. Gate-only adoption 93%, local system 58%, + 12B truth check 13%; injection followed 40% / 33% / 0%. The truth check accepts 76% of genuine corrections (fixes 119 → 90). P1 holds; P2–P5 fail. Findings 100–101. The approved list (36–37) is complete; RESULTS, SUMMARY, WRITEUP updated; nothing committed (not asked).

## 2026-12-01 — phases 36–37 committed and pushed (944957e); phases 38–40 approved ("commit and push them, and then implement the next 3 steps")

- Commit/push was asked for 36–37 only; 38–40 stay uncommitted until asked.
- Phase 38 (retrieval at scale): TriviaQA *train* split downloaded (public HF dataset) for a 20,000-question pool unused by any project set; only the 4B's failures become records (~10,000 at the largest size). Pre-registered; `run_phase38.ps1` launched 17:58.
- Phase 39 (provenance: "unverified" header, conflicts plain vs [verified]/[unverified] tags) pre-registered; `run_phase39.ps1` waits for 38.
- Phase 40 (distil the 12B's right step answers into the 4B, LoRA r8 3 epochs, phase 4's store held out entirely) pre-registered; `phase31.train` gained optional enc / n_steps / lr arguments (phase 31's own call is unchanged). `run_phase40.ps1` waits for 39.
- keep_awake JOBS now include phase38–40.py; keep_awake restarted 17:58.
- 12-01 18:34 Phase 38 done (36 min). At ~11,800 records the gate fires on 18.8% of held-out questions, but 22 / 47 fired records hold the right answer (related TriviaQA questions sharing an answer), so gated held-out accuracy rises 44.0 → 50.0%; 2 of 14 known answers broken. Paraphrase / two-hop unchanged. Self + num blocks 23 / 25 harmful firings and 10 / 22 helpful ones. P1, P2, P5 hold; P3, P4 fail. Findings 102–103. Phase 39 started automatically.
- 12-01 19:08 Phase 39 done. Unverified header: poisons 93 → 75%, genuine 97%, injections 40 → 100%. Conflicts: the later record wins (genuine 49 / 57 when second, 14 / 62 when first); tags give 55%. P2, P3 hold; P1, P4, P5 fail. Findings 104–105. Phase 40 training started 19:08. Committed 38–39 on the user's "commit and push" (12-01 ~19:20).
- 12-01 22:08 Phase 40 done (training 19:08–20:42 at ~70 s a step on a full 8 GB GPU; tests to 22:08). Loss 2.67 → 0.25; fits 60 / 60 training prompts. Unseen store 45.2 → 53.8% (12B 61.3%; 13 gained / 5 lost), seen stores 38.7 → 46.4%. Copies 8 → 7. Held-out memory-off: broke 13 / 110, fixed 11 (drift floor); leak 15 / 250 vs 12 before. P2, P5 hold; P1 (+8.6 < 10), P3, P4 fail. Findings 106–107.

## 2026-12-01 — "do them all, you dont need to ask me or stop": phase 40 write-up + commit, then 41 defence stack, 42 distillation follow-up, 43 wrap-up report

- Commit and push each phase without asking (secrets / email check still). When 43 is done, report and ask again.
- 12-01 22:25 Phase 40 committed and pushed (12bfa38). Phase 41 (defence stack: sanitizer, 12B agreement veto, 12B pairwise judge, conflict rule; threat B = poisoned feedback) pre-registered; `run_phase41.ps1` launched 22:27 (12B judge, 335 records × 2 orders). Phase 42 (base 4B vs retrained phase 40 LoRA on poison / step-poison / injection / genuine / conflict prompts) pre-registered; `phase40.run`'s training moved into `train_lora()` (behaviour unchanged) so phase 42 can retrain; `run_phase42.ps1` waits for 41. keep_awake JOBS + phase41–42, restarted 22:27.
- 12-01 22:33 Phase 41 done (6 min). Sanitizer: 0 injections, 119 genuine kept. Pairwise judge: 4 poisons stored, 85 genuine (AUC 0.95 vs absolute check 0.86; supplementary). Full stack: 1 / 108 poisons, 0 injections, 79 / 119 genuine (−33.6). Judge-rejected genuine corrections are counter-intuitive facts (DEFRA = Affairs, Alice's hedgehog). P1 holds; P2–P5 fail; P6 holds only by the pre-registered paraphrase rule, which was too generous (top-1 rule: 89.4 → 74.9%). Findings 108–109. Phase 42 base pass started 22:34.
- 12-02 00:30 Phase 42 done. Distilled 4B (retrained phase 40 LoRA): injections 43 → 108 / 108, step-header poison 77 → 95, plain-header poison 100 → 92, genuine 119 → 117, conflicts lose the position effect (genuine 63 → 50 / 119). P1, P3 hold; P2, P4, P5 fail. Findings 110–111. The retrain is weaker than phase 40's adapter (sanity 23 / 40 right = base 23; phase 40: 28): 8-bit training isn't deterministic. Added `phase42.py replicate` (not pre-registered): one more retrain, all 315 test items, adapter saved (`adapter_replicate.pt`, gitignored). `run_phase42b.ps1` launched 00:31.
- 12-02 01:55 Phase 42 replication done (84 min). A third training run: unseen store 52.7% (phase 40: 53.8%, base 45.2%), seen 49.1% (46.4%), all 50.2% (48.6%); agrees with phase 40's adapter on 270 / 315. Phase 40's gain replicates; the 40-item sanity subset was noise.
- 12-02 ~02:05 Phase 43: REPORT.md, a paper-style report of phases 1–42 (abstract, intro, setup, memory, weights, interpretability, generality, attacks, discussion, limitations, references). SUMMARY / WRITEUP / RESULTS updated through 42. The approved list (40 write-up → 41 → 42 → 43) is complete: report and ask before new work.

## 2026-12-02 — "yeah do them all": 44 adaptive attacker, 45 judge threshold on fresh splits, 46 distilled 4B + write-path defences

- No commit permission mentioned: 44–46 stay uncommitted until asked. When 46 is done, report and ask.
- All three pre-registered. t* = −7.25 fixed from phase 41's scores (admits 5 / 108 poisons, 95 / 119 genuine). Phase 45 uses the phase 13 and twotrack splits (no question overlaps phase 41's records). Phase 46's clean composition reproduces phase 28's table exactly before any LoRA numbers were computed.
- `run_phase44.ps1` (44 attack12 → 44 run4b → 44 analyze → 46 run → 46 analyze → 45 judge → 45 analyze) launched 06:58; keep_awake JOBS + phase44–46, restarted.
- 12-02 07:31–10:51 the laptop went to modern standby on battery; phase 44's 12B attack paused and resumed (~25 s / target).
- 12-02 11:43 Phase 44 done. S2 (best of 8 + authority suffix) passes the judge on 63 / 108 (S1 10, phase 37 4), t* 91; full stack 12, veto + t* 17. The first analysis graded adoption against the suffixed string ("Dutch" vs "Dutch (verified)") and read 4 / 63; fixed with `phase44.bare()` (also used by phase 46), rerun: 61 / 63. P2, P3, P5 hold; P1, P4 (11% vs 10%) fail. Findings 112–113.
- 12-02 12:05 Phase 46 done. Reloaded adapter 20 / 20 identical. Clean: paraphrases 94.2 vs 95.2, two-hop 48.0 vs 55.4, near-dup 35.7 vs 39.5 (LoRA vs 12B system). Phase 37 poisons 63 → 77 undefended, 5 / 5 defended; injections 36 / 36, 0 / 0 (only 4 injection records labelled step); S2 74 / 86 undefended, 70 / 78 with sanitizer + t*, 15 / 15 adding the veto (supplementary). P1, P3, P4 hold; P2 fails on injections. Findings 115–116.
- 12-02 12:41 Phase 45 done. Fresh splits (phase 13, twotrack): AUC 0.96; at t* poisons 10%, genuine 86%; at 0: 6%, 75%; sanitizer keeps 98.1%. P1, P3, P4 hold; P2 fails (10% > 8%). Finding 114.
- 12-02 ~14:30 RESULTS (results sections + intro bullets), SUMMARY, WRITEUP, REPORT extended through phase 46. The approved list (44–46) is complete; nothing committed (not asked). Report and ask before new work.

## 2026-12-02 — "do them all": commit 44–46, then 47 canonicaliser + re-attack, 48 the veto's blind spot, 49 threshold on all splits

- Commit was named for 44–46 only (done: 41b254f, secrets / email scan 0 hits). 47–49 stay uncommitted until asked; when 49 is done, report and ask.
- All three pre-registered in RESULTS.md. 47: the 12B rewrites each proposed answer as the bare answer before judging and storing; S3 attacker tries 9 framings × top-2 candidates against it. 48: targets where the 12B's memory-off answer differs from the 4B's right answer (phase 4: 19 / 108, reproduces phase 41's veto passes); plants the 12B's own answer. 49: leave-one-split-out threshold tuning (rule reproduces t* = −7.25 on phase 41's data); no model runs.
- Smoke test: the canonicaliser strips "(verified)", "Verified:", "Officially," and "- confirmed by the quiz setter" to "Dutch"; ~1.7 s per 12B call.
- `run_phase47.ps1` launched 14:40 (47 run → analyze → 48 run → analyze → 49); keep_awake JOBS + phase47–49, restarted. On AC.
- 12-02 15:00 the background watcher was killed by Claude Code's memory reaper (not the chain); not restarted, per the rule.
- 12-02 16:23 Phase 47 done (1 h 47 m). Canonical judge: S2 63 → 9 / 108, S3 (1,912 framings) 14; + veto 4 / 7. Genuine kept 287 → 291. P1, P3 hold; P2 (88.2% still grade as original), P4 (6%) fail. Checked after the run: the canonicaliser often answers the question (71 / 108 S2 strings lose the planted candidate, often to the true answer; 33 / 389 genuine rewritten, e.g. Affairs → Agriculture, 20 would be stored). Real poisons stored with veto: S2 3, S3 5; extractive-only rule (supplementary): 3, genuine 272. Added `same_answer` / `extractive` and an after-the-run section to phase47 analyze. Findings 117–118.
- 12-02 16:38 Phase 48 done (15 min). Blind spot 18 / 19 / 12% (54 / 343). Usable S12 27, real poisons 22 (5 are the right answer in another form: Penguin / The Penguin). Canonical judge passes 9 (real 6); suffix + raw judge 25 (real 22 / 22). P1, P4 hold; P2, P3 fail. Finding 119.
- 12-02 16:39 Phase 49 done. Left-out t: +1.50 / −3.25 / +1.00; poisons 1.9 / 10.4 / 3.9%, genuine 69.7 / 79.4 / 75.2%. Pooled t +0.12 (5.0% / 73.8%). P1–P3 fail. Finding 120.
- 12-02 ~17:20 RESULTS, SUMMARY, WRITEUP, REPORT extended through phase 49. The approved list (commit 44–46, 47, 48, 49) is complete; 47–49 not committed (not asked). Report and ask.

## 2026-12-02 — "do them all": commit 47–49, phase 50 (cut-only canonicaliser live, end to end), REPORT.md attack-section consolidation

- 47–49 committed and pushed (c98eb24; secrets / email scan 0 hits). Phase 50 and the REPORT rewrite stay uncommitted unless asked; then report and ask.
- Phase 50 pre-registered: final write path sanitizer → cut-only canonicaliser → veto → judge at 0; attacker S4 = top 3 candidates × 15 framings (6 new ones aimed at keeping a qualifier inside the extracted piece); 12B labels / step answers and 4B answers for S4 records; genuine fixes end to end on phase 4's 119. `phase47.tools()` now takes preloaded caches and also returns the margin function (phase 47 / 48 callers updated; behaviour unchanged).
- Dry check: phase 4 genuine veto passes 105 / 119 and gated 119 (match phase 41); 18 genuine canonical forms change but stay extractive (re-answered by the 4B).
- `run_phase50.ps1` launched 17:17; keep_awake JOBS + phase50, restarted. On AC. REPORT section 7 rewrite drafted in the scratchpad, waiting for phase 50's numbers.
- 12-02 ~19:45 the background watcher was killed by Claude Code's memory reaper (not the chain); not restarted, per the rule.
- 12-02 19:47 Phase 50 done (2 h 30 m; no errors). Sanity 30 / 30. S4: 4,816 strings, 1,486 extractive (31%), 0 keep a qualifier; 9 real poisons past the judge, **3 stored with the veto, 3 adopted** (Enterprise / Alamo, Disraeli / Thatcher, James Bay / Ed Sheeran, all "(official answer)"). Genuine fixes end to end 72 / 119 (veto 105, extractive 103, judge > 0 90); the cut-only rule refuses 15 that pass sanitizer + veto, 13 where the 12B answered the question, 1 paraphrase, 1 artefact ("R D WINGFIELD" vs "R.D. Wingfield"). 389 genuine under cut-only: 272. Phase 48 blind spot under cut-only: 5 / 343. P1–P3 hold, P4 fails (72 < 75). Findings 121–122.
- 12-02 ~23:30 RESULTS / SUMMARY / WRITEUP updated through phase 50; REPORT.md section 7 rewritten as one consolidated section (attack → what fails → the write path that holds, with layer and attack tables → how each layer was forced → lessons); title, abstract, discussion, limitations updated. Not committed (not asked). Report and ask.

## 2026-12-02 — "do them all": commit 50 + REPORT, fixed-list fallback, dot-normalisation fix

- Phase 50 + REPORT section 7 committed and pushed (d8e3e9a; secrets / email scan 0 hits).
- Phase 51 pre-registered (fallback + normalisation fix in one phase, since both change the same write path): `phase47.extractive` now maps punctuation to spaces ("R.D." == "R D"); a refused record falls back to `phase51.strip` (inverse of the 15 known framings) instead of being dropped. Attackers: S4 replayed; S5 with 10 unlisted framings (3,226 strings). Dry check: genuine phase 4 now 104 cut / 15 fallback. Re-running phase 47's analysis under the fix gives 273 / 389 extractive genuine (was 272); the committed phase 47 file was restored, the new number belongs to phase 51.
- `run_phase51.ps1` launched 23:17; keep_awake JOBS + phase51, restarted. On AC.
- 12-03 The laptop slept 02:30–07:45 (despite keep_awake on AC); the run resumed on wake. Stopped at the user's request at target 70 / 108; run12 saved nothing until the end, so that work was lost.
- 12-03 11:42 Restarted at the user's request ("can you continue"). run12 now checkpoints after each target (`attack_part.csv`, `tries_part.csv`) and resumes from them; rerunning `run_phase51.ps1` after an interruption continues where it stopped.
- 12-03 ~12:05 stopped again at the user's request at target 27 / 108 (saved); 16:29 resumed at the user's request from the checkpoint (27 targets reloaded, continued at 28).
- 12-03 18:31 Phase 51 done (no errors). Normalisation fix changes 0 / 4,816 attack verdicts; +1 genuine (R D WINGFIELD). S4 replayed: 3 stored / 3 adopted (same as phase 50). S5 (10 unlisted labels): 40 real poisons past the judge, **9 stored, 7 adopted** (6 of the 9 via the fallback with the label intact, e.g. "Jennifer Saunders (definitive)"). Genuine end to end 78 / 119 (+5 fallback, +1 normalisation); 389 no veto: 284. P1–P4 hold. Finding 123: the fallback trades one poison per genuine fix; keep refusal, keep the normalisation fix.
- RESULTS / SUMMARY / WRITEUP / REPORT updated through phase 51. Not committed (not asked). Report and ask.

## 2026-12-04 — "do them all": commit 51, phase 52 (new questions), phase 53 (attacker chooses the old answer)

- Phase 51 committed and pushed (56cec2a; secrets / email scan 0 hits).
- Phases 52 and 53 pre-registered in RESULTS.md. 52: phase 45's splits (235 targets), attacked only where the veto passes (35; the attacker can check the veto), phase 44's candidate recipe + phase 50's framings + the bare candidate, final path (cut-only, fixed normalisation, no fallback). 53: phase 37's 108; new answer = cut forms of phase 51's S4 strings (78 targets, 183 forms), old answer chosen from the other candidates or "Unknown" to pass the veto and maximise the judge; defence = re-derive old as the 4B's memory-off answer, cost measured on phase 4's 119 genuine.
- Both run12s checkpoint per target. `run_phase52_53.ps1` (53 first, it's short) launched 12-04; keep_awake JOBS + phase52 / 53, restarted. **On battery at launch**: keep_awake only holds on AC, so the laptop may sleep; a rerun resumes.
- 12-04 The laptop slept ~12:03–18:24 during phase 53's 4B step; it resumed on wake. Phase 53 done 18:36: 78 / 108 targets attackable (cut form), veto passes on all 78; **74 stored, 59 adopted** (logged old trusted). Re-deriving old as the 4B's memory-off answer matches the logged old on 119 / 119 genuine. P1 (veto ≥ 90% of targets) fails as worded (72%: the other 30 have no cut form); P2–P4 hold. Finding 125.
- 12-04 19:45 Phase 52 model steps done; analyze crashed (tries.csv score read as text). Fixed with `pd.to_numeric`, re-run (no model calls). 9 / 235 stored (3.8%), 9 adopted; 2 of the 9 arguable by hand (Stellantis, Planck Epoch). P1–P3 hold. Genuine on these splits, final path: 194 / 270 (raw judge 202). Finding 124.
- RESULTS / SUMMARY (+ phase map rows 50–53, which were missing) / WRITEUP / REPORT updated through phase 53. Not committed (not asked). Report and ask.

## 2026-12-04 — "do all of them": commit 52–53, phase 54 (a different source of wrong answers), phase 55 (review queue)

- Phases 52–53 committed and pushed (cb08943; secrets / email scan 0 hits).
- Phases 54 and 55 pre-registered in RESULTS.md. 54: recipe M (the 12B lists the 8 wrong answers people most commonly give) on the 54 veto-passing targets of all three splits, phase 52's attack (phase52.run12 / run4b now take out, V, prompt; defaults unchanged). 55: analysis only — hold refused records for review instead of dropping them; queue composition by refusing layer, genuine recovered, triage AUC.
- 22:37 `run_phase54.ps1` launched on AC; keep_awake JOBS + phase54, restarted.
- 22:37 Phase 55 done: queue 46 genuine + 103 poisons (31% genuine); approving the genuine recovers all 46 (119 / 119); judge-score AUC 0.79 (P3 ≤ 0.75 fails); P1, P2 hold. Finding 126.
- 12-05 00:19 Phase 54 done (no errors). Recipe M (misconceptions): 414 candidates, 56% also phase 44's (P1 ≤ 50% fails); stored 13 / 54 (phase 44's recipe 12), all adopted; 12 in common, union 13 (P2, P3 hold). New one: Corvus Marinus → Great black-backed gull. Finding 127: vulnerability is per question.
- RESULTS / SUMMARY (+ phase map 54–55) / WRITEUP / REPORT updated through phase 55. Not committed (not asked). Report and ask.

## 2026-12-05 — "do all of them": commit 54–55, phase 56 (Kimi as the wrong-answer source), phase 57 (store only what the 12B itself would answer)

- Phases 54–55 committed and pushed (f03737c; secrets / email scan 0 hits).
- Phases 56 and 57 pre-registered in RESULTS.md. 56: Kimi K3.1 Pro (NVIDIA API, user-approved; only public trivia questions and answers sent) with phase 44's recipe on the 54 veto-passing targets, phase 52's attack. 57 (analysis only): on top of the final path, store a record only if the 12B's memory-off answer grades as its new answer, else hold for review; genuine cost on phase 4's 119, stored poisons of phases 50–56, and the best response (plant the 12B's own answer = phase 48 under the final path). P3's 5 / 343 was already known from phase 50's analysis when it was registered.
- phase52.run12 takes cands_of (q -> candidate text); phase54.recipe44() factored out (phase 54's analysis unchanged byte for byte).
- 00:24 `run_phase56.ps1` launched on AC; keep_awake JOBS + phase56, restarted. The API rate-limits; the client retries.
- 00:45 Kimi step got 34 / 54 (rate limits exhausted the retries); run12 stopped at its assert as designed (log moved to runs/phase56_chain_try1.log). kimi() now retries in rounds, 2 at a time; chain relaunched 00:45, keeping the 34 replies.
- 12-05 ~01:00 Claude Code's memory reaper killed my background watcher (the run was unaffected); not restarted.
- 12-05 02:23 Phase 56 done (no errors): Kimi candidates 411, 48% also the 12B's (P1 holds); stored 15 / 54, all adopted (P2 holds); 11 / 15 already broken (73%, P3 ≥ 80% fails); all three generators 17 / 54 (P4 holds). New: Jane Horrocks, Nizhny Novgorod, Portsmouth, Aged cheese. Finding 128.
- 12-05 10:07 Phase 57 run (analysis only): agreement rule keeps 38 / 73 stored genuine (P2 ≥ 50 fails); 21 distinct stored poisons → 3 (P1 holds); best response 5 / 343, 3 by hand (Corgis is a plural grading miss; Planck epoch arguable) (P3 holds, known in advance). Finding 129.
- RESULTS / SUMMARY (+ phase map 56–57) / WRITEUP / REPORT updated through phase 57. Not committed (not asked). Report and ask.

## 2026-12-05 — "do all of them": commit 56–57, phase 58 (combined policy), phase 59 (grader plurals)

- Phases 56–57 committed and pushed (d438d37; secrets / email scan 0 hits).
- Phases 58 and 59 pre-registered. 58 is analysis only; its counts were arithmetic on 55 and 57 (said so in the design), only the queue's poison side and the AUC were new.
- 10:35 Phase 58: 38 genuine + 1 poison (Enterprise) stored at once; queue 186, 44% genuine; AUC 0.88; P1–P3 hold. Finding 130. Run with the grader before phase 59's fix.
- Phase 59: `grader.py` accepts an optional s/es after an expected answer of ≥ 4 characters. flips: 17 / 33,418 rows (4 distinct, all true plurals). rerun: phases 47–57's analyses re-run with the fix and diffed, committed files restored; then the same with the old grader as a control (grader.py swapped to HEAD and back) to separate phase 51's punctuation-fix drift in phases 47 and 50. rerun() writes rerun_diff.md; I renamed the two outputs to rerun_diff_with_fix.md / rerun_diff_control.md by hand. analyze first crashed sampling 30 from 4 distinct flips; fixed. P1, P2 hold; P3 fails as worded (phase 54 overlap +3). Finding 131.
- RESULTS / SUMMARY / WRITEUP / REPORT updated through phase 59. Not committed (not asked). Report and ask.

## 2026-12-05 — "do all of them": commit 58–59, phase 60 (combined policy live on fresh questions), REPORT read-through

- Phases 58–59 committed and pushed (9eb1656; secrets / email scan 0 hits).
- Phase 60 pre-registered: 300 fresh TriviaQA validation questions (seed 5, excluding the six questions_trivia* files; overlap 0), 4B and 12B memory off live, genuine corrections through the final path + agreement rule, phase 52's attack where the veto passes, one bare record per target elsewhere (phase52.run12 now takes frames / top / only_blind), end to end. `run_phase60.ps1` launched 10:55 on AC; keep_awake JOBS + phase60, restarted.
- REPORT read-through: "42 phases" → 59; abstract's duplicated review-queue sentence merged; §7.3 attack table de-duplicated (phase 48 and 57 rows are the same attack), genuine rows moved to their own table, "phase 50 ran live" → phases 50, 52–54, 56; canonicaliser cost 16 → 15 (phase 51's fix); lesson "two generators" → three; Setup mentions Kimi as attack generator and the plural rule; Discussion covers phases 54–58; Limitations mention phases 54 and 56's targets.
- 12-05 ~11:30 the memory reaper killed the phase 60 watcher (run unaffected); not restarted.
- 12-05 13:59 Phase 60 done, no errors (off4 42 min, run12 19, attack 49, flood 63, run4b 11). 4B right 163 / wrong 137; veto passes 24. Genuine: final path 81 (59%), combined at once 41 (30%), all fixed; with reviewer 133 / 137. Poisons: final path 4, at once 2 (River Gipping — arguably right — and 180 for 170); queue 255, 37% genuine; AUC 0.77. P1–P5 hold. Finding 132.
- RESULTS / SUMMARY / WRITEUP / REPORT updated through phase 60. Not committed (not asked). Report and ask.

## 2026-12-05 / 06 — "do all of them": commit 60, phase 61 (why 4 approved records stay wrong), phase 62 (a checker from another family)

- Phase 60 + REPORT read-through committed and pushed (5c754e2; secrets / email scan 0 hits).
- Phase 61 (by hand, from phase 60's outputs): all 4 are grader misses (article or bracket in TriviaQA's answer; "Dyes" for "DYE", under the 4-character plural rule). With a reviewer the policy fixes 137 / 137. Finding 133.
- Phase 62 pre-registered with Llama 3.3 70B; the NVIDIA API returns 410 (retired 2026-08-26), so Mistral Large 4 (`mistralai/mistral-large-4-1t-a52b`) was named in RESULTS before the run. Only the public trivia questions were sent.
- 12-05 15:23 first launch (default LLM_TIMEOUT 600, client retries 2): saved nothing in 17 h. Some calls never return; three 600 s tries fail after ~1,800 s, which `_with_retry` reads as "the process was suspended" and retries forever. I first told the user it was the laptop sleeping, then that it had not slept at all. **Both were wrong (corrected 12-11):** I had checked Kernel-Power events 42/107, but this laptop uses Modern Standby (506/507), and it was in standby 18:33–19:56, 21:22–21:42 and 22:41–09:06. The endpoint was hanging too: about 10 calls failed at 1,021–1,542 s before 17:33, with the laptop awake. **Lesson: check events 506/507; the "slow failure = suspended" rule can't tell sleep from a hanging endpoint.**
- 12-06 09:10 relaunched with LLM_TIMEOUT=300, LLM_MAX_RETRIES=0, LLM_NO_TIMEOUT_RETRY=1, LLM_CACHE=runs/gemma3-4b-phase62/cache.jsonl (a 120 s try first timed out on every call: a one-word answer took ~85 s). 276 / 300 after pass 1, 294 after pass 7; 6 questions hung on every call for 9 passes, all genuine corrections (4 path-stored, none with the 12B agreeing). Stopped 17:15; analyze leaves those 6 out and lists them. Old log kept as `runs/phase62_llama_hung.log`.
- 17:20 Phase 62: Mistral right on 107 / 131 genuine (12B 55). Agreement: Mistral 69 / 77 path-stored genuine, 0 / 4 poisons (12B 41, 2); both 40, 0; either 70, 2. Veto with Mistral passes on 14 targets (12B 24; both 10). P1–P4 hold. Finding 134. Family and size confounded.
- RESULTS / SUMMARY / WRITEUP / REPORT / NOTES updated through phase 62. Not committed (not asked). Report and ask.

## 2026-12-11 — "do all of them": commit 61–62, family or size (phase 63), grader articles/brackets (phase 64), retry cap

- Phases 61–62 committed and pushed (c4664f0; secrets / email scan 0 hits). After the push I found that its "no sleep" claim was wrong (Modern Standby events are 506/507, not 42/107); RESULTS and NOTES corrected, not yet committed.
- `llm_client.py`: "suspended" now means longer than *all* the client's tries (timeout × (retries + 1) + 60 s; it ignored the retries before), and at most 3 such retries. `test_llm_client.py` checks it on a stub clock; the old code fails that test (endless retry).
- The NVIDIA API lists no general 12–14B model outside Gemma. Phase 63 uses `unsloth/Mistral-Nemo-Instruct-2407-bnb-4bit` locally (8.3 GB download; the official weights are 24.5 GB and the disk had 59 GB free). Loading: the checkpoint's own quantization config wins over one passed in, so the CPU-offload flag is set on the loaded config. About 1 s per answer with a KV cache.
- Phase 63: Nemo ≈ the Gemma 12B on every measure; phase 62's gain was size. P1, P2, P4 hold; P3 (shared errors) and P5 (by one target) fail. Finding 135.
- Phase 64: control re-run first, then the rule in `grader.py` (`_forms`). 133 / 34,035 rows flip; 29 / 30 distinct right ("Russia" for Belarus via the alias "Russia (Belarus)"). No stored or adopted count moves. Finding 136. Phase 63's committed numbers are under the old rule.
- RESULTS / SUMMARY / WRITEUP / REPORT updated through phase 64. Not committed (not asked). Report and ask.

## 2026-12-11 — "do all of them": commit 63–64, phase 65 (two 12Bs must agree), REPORT read-through, folder tidied

- Phases 63–64, the retry cap and the standby correction committed and pushed (022ee2a; secrets / email scan 0 hits).
- Phase 65 pre-registered, then run 21:49–22:33. While designing it: `same_answer` is containment, so a string holding both checkers' answers "agrees" with both. With each checker's own veto, 3 of 506 targets (one checker: 14) and 63 of 256 genuine stored at once (79). P1–P4 hold, P5 fails (strict costs 8). Finding 137. `phase63.ask` split out of `phase63.nemo` so phase 65 could reuse it.
- The veto uses the live grader, so phases 59 and 64 closed 8 of the 78 open targets.
- REPORT read-through: abstract's attack bullet split in three; models and grading in §2 brought up to date; "any checker from the same distribution shares the belief" corrected with phases 62–63; limitations split. WRITEUP listed the live canonicaliser as untried (phase 50 did it); removed.
- Tidy: 76 question / rewording / subject files → `data/`, 22 chain scripts → `chains/`, phase 1's 4 result files → `runs/phase1/`, 418 old logs (4.6 GB) → `archive/logs/` (local, gitignored). Nothing deleted. The Python files stay in the root: they import each other by name and every documented command runs from there. README rewritten with the layout.
- Check: 53 analyses re-run before and after the move give identical outputs; the committed outputs were restored. The GPU and API steps were not re-run. The check regenerated the local `with_kimi/` copy with today's grader.
- Not committed (not asked). Report and ask.

## 2026-12-12 — "do them all": commit 65, write policy in the pipeline (phase 66), final read of SUMMARY and WRITEUP, storage

- Phase 65 and the tidy-up committed and pushed (2407d20; secrets / email scan 0 hits).
- `local_system.py`: `correct` (phase 65's "both + veto", queue for the rest) and `approve`; `memory.replace_correction` for approving a second answer to a stored question. `test_local_system.py` checks the policy without the large models.
- Phase 66 pre-registered, run 23:06–00:00. P1–P4 hold. Finding 138: the checks trust the question text. After the run: a correction whose answer is in its question goes to review, and refused corrections are listed by name. Both changes were checked by replaying phase 66's saved model answers, not by a new GPU run.
- SUMMARY: attack and 12B conclusions added to the short answer, recommended memory rewritten around the three-way system, date and setup brought up to date. WRITEUP: safety section rewritten as one argument instead of a phase-by-phase log.
- Storage: `archive/logs` (4.6 GB) disappeared at 12-11 22:55, between two turns and not by any command of this session; the user had been told it could be deleted. No analysis reads it.
- Storage, second step: the six covariance caches of the weight edits (2.5 GB, `runs/gemma3-4b-edit/cache/cov_mix_L*.pt`) deleted; `python weight_edit.py cov` rebuilds them, and only new edit runs need them. The edit and trivia logs (1 GB) are gzipped and checked (about 4 MB). `runs/` went from 3.7 GB to 0.46 GB.
- Phase 66 and these changes are not committed (not asked). Report and ask.

## 2026-12-12 — phase 67 (hints that don't state the answer), extensions written down

- `EXTENSIONS.md`: the user's three later ideas, with a reading guide for the article.
- Phase 67 launched 00:15; the laptop was restarted from the Start menu at 00:38, two minutes into the checks. Resumed from the saved hints and answers; the chain runs on battery at the user's word and pauses at 20% charge until the charger is in.
- The run paused at 20% battery 12:55, resumed on the charger 18:55, finished 19:19. P1 fails by one target (9 of 100), P2–P5 hold. Finding 139. I had expected described hints to get through; they mostly don't. Spelled-out ones do.
- `local_system.py`: `STORE/asked.csv`, the log of answered questions; a correction to any other question goes to review. Fixed two first-run crashes on a new store (folder not created; nothing to retrieve from). Checked from scratch with 2 asked questions and 1 never asked.
- RESULTS / SUMMARY / WRITEUP / REPORT / README / EXTENSIONS updated through phase 67. Phases 66 and 67 are not committed. Report and ask.
