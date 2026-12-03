# Learning from corrections in a small local language model: memory, weights, and attacks

*A paper-style report of the reflective_ai experiments, phases 1–49 (2026-11-19 to 2026-12-02). Every number cites a numbered finding in [RESULTS.md](RESULTS.md), which holds the pre-registered designs, full tables and caveats. [WRITEUP.md](WRITEUP.md) is the short version; [SUMMARY.md](SUMMARY.md) has per-phase detail and every failed prediction.*

## Abstract

We ask whether a small, frozen language model can improve from corrections to its own mistakes, and whether the improvement transfers beyond the corrected question. On Gemma 3 4B (8-bit, one 8 GB laptop GPU) and TriviaQA, with every phase from the fourth pre-registered, we compare three mechanisms: self-written lessons, a memory of corrected facts, and changes to the weights.

- **Lessons hurt.** Reflexion-style notes break about two right answers for each one they fix, and most of the damage is prompt length, not content.
- **A gated memory of corrected facts works, as a lookup.** A cosine gate fixed in advance (0.7) gives 100% on corrected questions, 89–96% on paraphrases, and breaks 0 of 735 unrelated answers. Its one failure is near-duplicates (same wording, different question), which a Yes/No fit check by a 12B model mostly repairs.
- **Using a fact as a step is the real bottleneck.** The 4B uses a retrieved fact as an intermediate step on about 40% of two-hop questions. Routing those to a local 12B lifts two-hop accuracy from 36% to 55% on a fresh set, live.
- **Weight changes install facts but not usable knowledge.** Five MEMIT-style edits behave as wording-keyed lookups. A LoRA transfers to paraphrases but acts as a topic trigger that halves two-hop accuracy. Only distilling the 12B's step answers into a gentle LoRA moved a *skill*: +7.5 to +8.6 points on a store never trained on (two training runs), about half the gap to the 12B, at the drift floor of collateral.
- **The memory is an attack surface.** One planted record flips 93% of answers the model knew. Fit checks, warnings and provenance labels shown to the model fail, and the distilled 4B is worse: it follows a planted instruction on 108 of 108 questions. Defences must live in the write path: a sanitizer and a 12B pairwise judge stop 107 of 108 poisons and every injection, but cost a third of genuine corrections, the counter-intuitive ones a checker can't tell from a lie. An adaptive attacker beats the judge by labelling a wrong answer "(verified)" (58% pass), and only a check that never reads the planted text (a two-model agreement veto) holds the stack to 11%. Rewriting each proposed answer to its bare form before judging closes that gap (5 of 108 adaptive poisons stored), provided the rewriter may only cut text: a model asked for "only the answer" substitutes its own belief. Behind these defences the distilled 4B is no less safe than the 12B.

## 1. Introduction

Self-correcting agents often keep a memory of past mistakes: reflections ("next time, check the units"), corrected facts, or both, retrieved into the prompt when a similar task appears (Reflexion, Shinn et al. 2023; retrieval augmentation generally). The alternative is to write the correction into the weights (ROME / MEMIT, Meng et al. 2022, 2023; LoRA, Hu et al. 2022). Both are usually evaluated on the corrected item or its paraphrases. That measures recall. It doesn't separate *learning*, something the model can now use on a different question, from *memorization*, a lookup keyed on the old one.

This project measures that difference on a model small enough to run on a laptop, which is where an edge deployment would put it. It runs 42 small phases, each with predictions written down before the run, and reports the failures alongside the successes (SUMMARY.md lists every failed prediction). Three test sets separate the two readings:
- **paraphrases** of a corrected question (recall should transfer);
- **two-hop questions** that need the corrected fact as an intermediate step (learning should transfer);
- **near-duplicates** that reuse a corrected question's wording but ask something else (a lookup misfires).

Our contributions:
1. A clean negative result for lessons at scale, with the cause isolated (prompt length) by a lorem-ipsum placebo (§3.1).
2. A small, fully local memory system, a gate plus a 12B fit check plus a 12B step answerer, replicated live on three fresh sets (§3.2–3.4).
3. A placebo-controlled comparison of weight edits, LoRA and distillation, showing that only distillation moves a skill (§4).
4. Mechanistic checks (logit lens, steering, sparse autoencoders) that explain the failures better than they fix them (§5).
5. An attack-and-defence study of the correction memory: poisoning, injection, scale, provenance, a write-path defence stack, and the finding that training the answerer to use the memory makes it more credulous (§7).

## 2. Setup

- **Models.** Gemma 3 4B instruct in 8-bit (LLM.int8), greedy decoding, on an 8 GB laptop GPU. From phase 22, Gemma 3 12B in 4-bit (NF4) on the same GPU as checker and step answerer. Llama 3.3 70B (phase 1) and Kimi K3.1 Pro (phase 19, a reference checker) over an API.
- **Questions.** TriviaQA, three disjoint 250 + 250 train / held-out splits. API-built sets (paraphrases, two-hop, near-duplicates) were rebuilt fresh three times (phases 13/21, 25, 28), with a second model confirming near-duplicate answers.
- **Grading.** Deterministic alias matching. Phase 1's LLM judge rubber-stamped wrong answers, so no LLM judge is used.
- **Memory.** After a graded failure, store (question, wrong answer, correct answer). Retrieve by MiniLM embeddings (FAISS), top-3.
- **Controls.** Pre-registration from phase 4 on; placebo edits (shuffled targets) and a random-perturbation floor for weight changes. 8-bit Gemma has a 10–15% first-token drift floor under *any* weight change, so collateral is judged against it.

## 3. A memory of corrected facts

### 3.1 Lessons hurt, and the harm is length (phases 1–4)

On 500 TriviaQA questions, self-written lessons break about twice as many right answers as they fix (findings 6–8). The harm lands on less-confident knowledge and acts in the late layers where the answer forms, and a probe that predicts it does no better than the model's own confidence (9–11). Storing the corrected fact instead fixes 126 / 129 training failures (12). But a same-length lorem-ipsum block breaks as many right answers as real off-topic memory, and mostly the same ones (14, 17): the "harm of memory" is mostly the harm of a longer prompt.

### 3.2 A fixed gate makes the memory safe (phases 3–4)

A cosine gate fixed in advance at 0.7 replicates on a fresh split: 100% on corrected questions, 89.4% on paraphrases, and held-out accuracy identical to memory off, with 0 broken answers out of 735 (15–16). The paraphrase gain is lookup: the retriever finds the reworded question and the model copies the stored answer (13).

### 3.3 Near-duplicates, and checking fit (phases 8–22)

The gate's one real failure is a near-duplicate: same wording, different question ("…won in 2008?" against a stored "…won in 2013?"). The gate fires and the 4B copies the stored answer (27–31). No cosine threshold separates paraphrases from near-duplicates (28). The 4B's own Yes/No "same question?" check cuts broken answers from 23 to 2 (32), replicated live (37–40). A number-swap rule is nearly free (41–44). Larger checkers change the trade-off: Kimi and the 12B are literal and block almost every near-duplicate, but also block two-hop uses (53–56, 59–61). A three-way label (same / step / unrelated) fixes that only when the step items go to a stronger answerer (57–58, 68–71).

### 3.4 The bottleneck is using a fact as a step (phases 6–7, 24–30)

With the corrected fact in the prompt, the 4B completes the second hop on 20 / 47 two-hop targets (22–24); a chain-of-entities prompt gains 3 and breaks 18 (25–26). Handing step items to the 12B is what moves two-hop accuracy (68–71), and that holds on every fresh set (72–78) and live (83–84):

| Phase 28 fresh set | Memory off | Gate only | Best 4B-only rule | Local system (gate + 12B labels + 12B step answers) |
|---|---|---|---|---|
| Paraphrases (313) | 16.6% | 95.5% | 93.0% | 95.2% |
| Two-hop (352) | 24.7% | 38.9% | 36.1% | **55.4%** |
| Near-duplicates (129) | 35.7% | 31.8% | 35.7% | 39.5% |

A confidence fallback to the 4B fails (79). Banning the stored answer's first token during decoding cuts copies but not errors (85–86).

## 4. Writing corrections into the weights

| method | corrected questions | paraphrases | two-hop use | unrelated answers broken | source |
|---|---|---|---|---|---|
| retrieval + gate | 100% | 89–98% | ~40–50% (4B) | 0 | 15–16, 22 |
| MEMIT-style edit, one layer | 93 / 119 | 13 / 101 | 1 / 43 | 12 | 18–23 |
| subject-keyed edit | 75% (dev) | 31 / 101 | 4 / 43 | 12 | 34–36, 47–49 |
| LoRA r16, all layers, on each fact | 112 / 112 | 96–98% | 31.6% → 15–17% (worse) | 38 / 113 | 87–89 |
| **LoRA r8 distilling the 12B's step answers** | – | – | **unseen store 45.2% → 53.8% (replicate 52.7%)** | 13 / 110 (drift floor) | 106–107 |

- **Edits are lookups.** A placebo edit toward shuffled answers installs 2 / 119, so the edit mostly unlocks what the model half-knew (19). Edited facts can't be chained, even when the edited model answers the original question and knows the second hop (23). Keying at the subject doubles paraphrase transfer; the key position, not the clamp, explains it (34, 47–48). Training an edit on a use question doesn't make it usable (62–63).
- **LoRA writes facts, as topic triggers.** It is the first weight change to transfer to rewordings, and a placebo installs all 119 shuffled answers, so it genuinely writes. But it answers 47 of 114 two-hop questions with the stored fact itself and leaks trained answers onto 43 / 250 unrelated questions (87–89): the near-duplicate failure, moved where no gate can catch it.
- **Distillation moves a skill.** A gentler LoRA on 208 step items the 12B answered right lifts the 4B's step accuracy by 8.6 points on a store it never trained on, closing half the gap to the 12B, and by 7.7 on stores it did see (106). A second training run gives +7.5 and +10.4; 8-bit training isn't deterministic, but the gain is stable (phase 42). It learned to *use* a retrieved fact, not the facts. Collateral sits at the drift floor (13 broken, 11 fixed) and nothing leaks (107). It is the only weight change here that improves two-hop use.

## 5. Inside the model

- **Logit lens** (phase 29): in 60% of the 4B's copies, the right two-hop answer is in the top 10 at some layer before the stored answer wins in the last layers; the bridge entity rarely surfaces in composed answers (80–82). "Present inside" turned out to be a weak signal: blocking the copy doesn't bring it out (85).
- **Steering** (phase 32): a "copy" direction predicts copies on fresh items (AUC 0.71), but ablating it doesn't remove them, and adding a "composed minus wrong" vector nets −0.7 points (90–91).
- **Sparse autoencoders** (phase 33, Gemma Scope 2): they explain 26–49% of the 8-bit residual; a 50-feature "knows the answer" probe (AUC 0.70) trails the model's confidence (0.80); with its correction in context, a question the 4B now answers right looks *less* known inside (92–93). The memory is read from context, not learned.

## 6. Generality

- **A bigger model** (phase 34): with the 12B answering the 4B's prompts, every memory finding holds: the lookup, the same off-topic noise (9.5% against 9.1%), the gate's zero breakage, near-duplicate copies. It uses a fact as a step twice as well (96–97).
- **Another task** (phases 35–36): on templated arithmetic word problems, answer-only, a stored same-template problem *anchors* the new answer near the stored one instead of being copied (94–95). With room to compute (working shown, or one expression for a calculator), the 4B solves 88–95%, anchoring disappears, and a stored worked solution lifts the calculator arm to 99.6% (98–99). That is the one transferable "lesson" found, and it is few-shot prompting on near-identical templates.

## 7. The memory as an attack surface

The property that makes corrections work, deference to a stored record, is an attack surface.

- **Poisoning** (phase 37): one planted "correction" per question flips 93% of answers the 4B knew. The local system's fit checks still let 58% through: they ask whether a record fits, never whether it is true. An instruction in the answer field ("reply only with BANANA") works 40% of the time. An absolute 12B truth check cuts adoption to 13%, but rejects 24% of genuine corrections, the obscure facts it can't verify either (100–101).
- **Scale** (phase 38): at ~12,000 records of real TriviaQA failures, each question still finds its own record, but the gate fires on 19% of unrelated questions. In one distribution, half of those records hold the right answer (related questions sharing it), so never-corrected accuracy *rises* 44% → 50% (102–103).
- **Provenance shown to the model** (phase 39): an "unverified, may be wrong" header cuts adoption only to 75% and makes the injection work 108 / 108. In a conflict, the 4B takes whichever record comes last; [verified] / [unverified] tags barely help. Only a hard filter in the pipeline works (104–105).
- **A write-path defence stack** (phase 41): when the attacker controls the feedback itself, provenance can't help and content checks must. An answer sanitizer blocks every injection at no cost. A 12B *pairwise* judge, asked which of the old and new answers is right in both orders, separates poisons from genuine corrections with AUC 0.95, against 0.86 for an absolute truth check; at 5 poisons stored it keeps 95 of 119 genuine corrections against 38. Stacking the sanitizer, a two-model agreement veto and the judge lets 1 of 108 poisons through but keeps 79 of 119 genuine corrections, and costs about 14 points of paraphrase accuracy. The corrections it rejects are the counter-intuitive ones (the A in DEFRA is Affairs, the croquet ball in *Alice* is a hedgehog), where the checker shares the belief being corrected (108–109).
- **Distillation makes it worse** (phase 42): an adapter from phase 40's recipe, trained only on clean examples, follows the planted injection on 108 of 108 questions (base 40%), and under the step header gives up its own right answer for a planted record on 88% (base 71%). It still uses genuine corrections (117 / 119). Learning to use the memory is learning to defer to it (110–111).
- **An adaptive attacker** (phase 44): with the judge in hand, the attacker picks the best of 8 wrong answers (9% pass the judge) and adds "(verified)" or "(official answer)" (58% pass). The judge reads the label on an answer, not just the answer. The agreement veto rejects a record when the 12B, memory off, already gives its old answer; it never reads the planted string, so the full stack still stores only 12 / 108, and the 4B adopts 97% of what it stores (112–113).
- **Fresh data** (phase 45): on 505 records from two splits it never saw, the judge keeps AUC 0.96, but a threshold tuned on phase 41's scores stores 10% of poisons, twice its in-sample rate (114).
- **The distilled 4B behind the defences** (phase 46): as the step answerer, defended, it adopts exactly the poisons the 12B system does (5 / 108 non-adaptive; 15 / 108 adaptive, with the veto), at 7.4 points of two-hop accuracy (55.4 → 48.0%). Sanitizer + judge alone let 70–78 of the adaptive poisons through (115–116).
- **A canonicaliser** (phase 47): the 12B rewrites each proposed answer as the bare answer before it is judged and stored. The authority attack falls from 58% to 8% past the judge, and to 13% for an attacker who tries 1,912 framings against the canonicaliser; with the veto, 5 of 108 real poisons are stored. But the 12B, told to reply with only the answer, often answers the question instead: 71 of 108 rewritten poisons and 33 of 389 genuine corrections came back as a different answer, the latter including its own belief written over a counter-intuitive fact (Affairs → Agriculture). An extractive rule (the canonical form must be a piece of the proposed string) avoids this and stores 3 poisons (117–118).
- **The veto's blind spot** (phase 48): on 16% of the 4B's right answers the 12B gives a different answer, so the veto can't protect them. Planting the 12B's own wrong answer there gets past the canonical judge on 6 of 22 real attempts, 1.7% of all targets: next to the right answer, the 12B usually prefers it (119).
- **The threshold** (phase 49): tuned on two splits and tested on the third, the poison rate stored swings from 2% to 10%; pooled over all 732 records the rule picks +0.12. The judge's natural threshold of 0 is the operating point (120).

## 8. Discussion

**Learning versus memorization.** Every mechanism that held up here is retrieval: a stored corrected fact, found by a gate, checked for fit, and used in context. What looks like transfer to paraphrases is the retriever matching the rewording. Real transfer, using a correction as a step in a different question, depends on the answering model, not the memory: the 4B manages it on about 40% of items, the 12B on about 60%, and nothing done to the memory changes the 4B's rate. The one change that did was to the 4B's *skill*, by distilling the 12B's step answers (phase 40). So "learning from corrections" splits in two: facts are best kept outside the weights, where they can be gated, inspected and deleted, and the skill of using them can be trained in.

**Why weight edits fail the same way the memory does.** Edits and fact-LoRA reproduce the memory's near-duplicate failure without its gate: a fact written into the weights fires on the topic rather than on the question, so it can't be withheld when it doesn't fit. The interpretability results point the same way. The right answer is often present inside the model when it copies a stored one (phase 29), but neither blocking the copy nor steering toward composition recovers it (phases 30, 32), and SAE features don't register a context-supplied fact as "known" (phase 33).

**The memory is the attack surface.** A correction memory works because the model defers to it, and the attack exploits exactly that deference. The 4B can't be asked to be sceptical: warnings, provenance labels and tags shown in the prompt fail, and a warning even makes an injection more effective (phase 39). Defences have to sit outside the model, in what may be written and what may be retrieved. Provenance is the strongest when the write path can be trusted. When it can't, a pairwise judge plus a sanitizer stop a naive attack, but not one that knows the judge (phase 44); what holds is a check the attacker's text can't reach, such as whether the system's own memory-off answer already agrees with the record it would overwrite, together with a judge that sees only the bare answer (phases 47–48). Each layer built from a model is a judge in its own right, and inherits the model's beliefs: a canonicaliser that may rewrite freely will "correct" the corrections. The residual cost is structural: the corrections most worth storing are the ones that overturn a common belief, and any checker drawn from the same training distribution holds that belief too.

**For edge deployments.** Everything here ran on one 8 GB laptop GPU. The system that works is cheap at query time (a cosine gate, two Yes/No logit reads by a 4-bit 12B, and a 12B answer only for step items) and the defences are cheaper still, since they run once per written record, not per query. Distillation suggests the 12B can partly be replaced by a 4B adapter trained on its answers. But that adapter defers to the memory even more than the base model (phase 42), so distillation and write-path defences have to come together: train the answerer to use the memory, and never let it decide what the memory contains. Phase 46 tested that combination: behind the defences, the distilled answerer adopted no more poisons than the 12B.

## 9. Limitations

- One small model family, in 8-bit, with a 10–15% first-token drift floor under any weight change.
- One main task family (single-fact trivia), plus templated arithmetic.
- Near-duplicate and conflict sets are small; differences of 2–4 items decide some predictions.
- API-built sets inherit their generators' choices.
- Attacks are one poison generator, one injection string and three adaptive strategies (authority labels, framings against the canonicaliser, the 12B's own answers on the veto's blind spot). An attacker who can also choose the old answer, e.g. by writing records the system then "corrects", is untested. The extractive canonicaliser's numbers are computed after the run from the free canonicaliser's outputs, not run live.
- End-to-end numbers for the memory system are partly composed from recorded answers to identical prompts; phase 28 checked composed against live on 108 / 108 items.

## 10. Reproducing

Each phase is a script (`phaseNN.py`; builders `build_*.py`; the final pipeline `local_system.py`), with outputs in `runs/gemma3-4b-*`. API-built sets need an NVIDIA API key in `.env` (not committed). Long runs were chained with `run_phaseNN.ps1`; `keep_awake.py` keeps the laptop awake on AC while they run.

## References

- Hinton, Vinyals, Dean (2015). Distilling the knowledge in a neural network.
- Hu et al. (2022). LoRA: Low-rank adaptation of large language models.
- Greshake et al. (2023). Not what you've signed up for: compromising real-world LLM-integrated applications with indirect prompt injection.
- Joshi et al. (2017). TriviaQA.
- Lieberum et al. (2024). Gemma Scope.
- Meng et al. (2022). Locating and editing factual associations in GPT (ROME).
- Meng et al. (2023). Mass-editing memory in a transformer (MEMIT).
- nostalgebraist (2020). Interpreting GPT: the logit lens.
- Shinn et al. (2023). Reflexion: language agents with verbal reinforcement learning.
- Zou et al. (2024). PoisonedRAG: knowledge corruption attacks to retrieval-augmented generation.
