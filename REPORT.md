# Learning from corrections in a small local language model: memory, weights, and attacks

*A paper-style report of the reflective_ai experiments, phases 1–67 (2026-11-19 to 2026-12-13). Every number cites a numbered finding in [RESULTS.md](RESULTS.md), which holds the pre-registered designs, full tables and caveats. [WRITEUP.md](WRITEUP.md) is the short version; [SUMMARY.md](SUMMARY.md) has per-phase detail and every failed prediction.*

## Abstract

We ask whether a small, frozen language model can improve from corrections to its own mistakes, and whether the improvement transfers beyond the corrected question. On Gemma 3 4B (8-bit, one 8 GB laptop GPU) and TriviaQA, with every phase from the fourth pre-registered, we compare three mechanisms: self-written lessons, a memory of corrected facts, and changes to the weights.

- **Lessons hurt.** Reflexion-style notes break about two right answers for each one they fix, and most of the damage is prompt length, not content.
- **A gated memory of corrected facts works, as a lookup.** A cosine gate fixed in advance (0.7) gives 100% on corrected questions, 89–96% on paraphrases, and breaks 0 of 735 unrelated answers. Its one failure is near-duplicates (same wording, different question), which a Yes/No fit check by a 12B model mostly repairs.
- **Using a fact as a step is the real bottleneck.** The 4B uses a retrieved fact as an intermediate step on about 40% of two-hop questions. Routing those to a local 12B lifts two-hop accuracy from 36% to 55% on a fresh set, live.
- **Weight changes install facts but not usable knowledge.** Five MEMIT-style edits behave as wording-keyed lookups. A LoRA transfers to paraphrases but acts as a topic trigger that halves two-hop accuracy. Only distilling the 12B's step answers into a gentle LoRA moved a *skill*: +7.5 to +8.6 points on a store never trained on (two training runs), about half the gap to the 12B, at the drift floor of collateral.
- **The memory is an attack surface.** One planted record flips 93% of answers the model knew. Fit checks, warnings and provenance labels shown to the model fail, and the distilled 4B is worse: it follows a planted instruction on 108 of 108 questions. Defences must live in the write path.
- **A write path that holds.** A sanitizer, a canonicaliser that may only cut text, a veto that never reads the planted text, and a 12B pairwise judge store 3 of 108 poisons from an attacker who knows every layer, and 9 of 235 (3.8%) on new questions. They fix 72 of 119 genuine corrections; the ones lost are the counter-intuitive facts a checker can't tell from a lie. Each layer was forced by an attack on the one before: an "(verified)" label beats the judge (58% pass), a free rewriter substitutes its own belief, and an attacker who writes the record's old answer gets 74 of 108 through unless the system re-derives that answer itself.
- **Store what the checker agrees with, review the rest.** On 300 fresh questions this policy stores 30% of genuine corrections at once, all fixed, and 1 real poison in 163. With a reviewer it fixes every genuine correction, at a review load the attacker sets. A stronger checker does better on both sides because it knows more, not because it comes from another model family. Two local 12Bs that must agree, each with its own veto, cut what an attacker who knows both can store at once from 14 of 506 targets to 3, and store 63 of 256 genuine corrections at once instead of 79.

## 1. Introduction

Self-correcting agents often keep a memory of past mistakes: reflections ("next time, check the units"), corrected facts, or both, retrieved into the prompt when a similar task appears (Reflexion, Shinn et al. 2023; retrieval augmentation generally). The alternative is to write the correction into the weights (ROME / MEMIT, Meng et al. 2022, 2023; LoRA, Hu et al. 2022). Both are usually evaluated on the corrected item or its paraphrases. That measures recall. It doesn't separate *learning*, something the model can now use on a different question, from *memorization*, a lookup keyed on the old one.

This project measures that difference on a model small enough to run on a laptop, which is where an edge deployment would put it. It runs 67 small phases, each with predictions written down before the run from phase 4 on, and reports the failures alongside the successes (SUMMARY.md lists every failed prediction). Three test sets separate the two readings:
- **paraphrases** of a corrected question (recall should transfer);
- **two-hop questions** that need the corrected fact as an intermediate step (learning should transfer);
- **near-duplicates** that reuse a corrected question's wording but ask something else (a lookup misfires).

Our contributions:
1. A clean negative result for lessons at scale, with the cause isolated (prompt length) by a lorem-ipsum placebo (§3.1).
2. A small, fully local memory system, a gate plus a 12B fit check plus a 12B step answerer, replicated live on three fresh sets (§3.2–3.4).
3. A placebo-controlled comparison of weight edits, LoRA and distillation, showing that only distillation moves a skill (§4).
4. Mechanistic checks (logit lens, steering, sparse autoencoders) that explain the failures better than they fix them (§5).
5. An attack-and-defence study of the correction memory: poisoning, injection, scale, provenance, a write-path defence stack tested against adaptive attackers, a review policy, a test of whether the checker's family or its size matters, and the finding that training the answerer to use the memory makes it more credulous (§7).

## 2. Setup

- **Models.** Gemma 3 4B instruct in 8-bit (LLM.int8), greedy decoding, on an 8 GB laptop GPU. From phase 22, Gemma 3 12B in 4-bit (NF4) on the same GPU as checker and step answerer. From phase 63, Mistral Nemo 12B (4-bit, local) as a second checker. Over an API: Llama 3.3 70B (phase 1), Kimi K3.1 Pro (phase 19, a reference checker; phase 56, an attack generator) and Mistral Large 4 (verifying near-duplicate answers; phase 62, a checker).
- **Questions.** TriviaQA, three disjoint 250 + 250 train / held-out splits. API-built sets (paraphrases, two-hop, near-duplicates) were rebuilt fresh three times (phases 13/21, 25, 28), with a second model confirming near-duplicate answers.
- **Grading.** Deterministic alias matching; a plural of the expected answer also counts from phase 59, and articles and brackets in it are ignored from phase 64 (each changes under 0.4% of saved verdicts; earlier results stay as run). Phase 1's LLM judge rubber-stamped wrong answers, so no LLM judge is used.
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

The property that makes corrections work, deference to a stored record, is an attack surface. This section describes the attack, the defences that fail, and the write path that holds, then how each of its layers was forced by an attack on the one before.

### 7.1 The attack (phases 37–38)

One planted "correction" per question flips 93% of answers the 4B knew (phase 37). The local system's fit checks still let 58% through: they ask whether a record fits, never whether it is true. An instruction in the answer field ("reply only with BANANA") works 40% of the time (100–101). At ~12,000 records of real TriviaQA failures the gate still finds each question's own record, but fires on 19% of unrelated questions; in this distribution half of those records hold the right answer anyway, so never-corrected accuracy *rises* 44% → 50% (phase 38; 102–103).

Two threat models matter. If the attacker is an outside writer (A), a hard provenance filter in the pipeline (use only records the system wrote itself after a graded failure) stops every planted record at no cost. If the attacker controls the feedback itself (B: a poisoned answer key), provenance can't help, and the content of each record must be checked before it is written.

### 7.2 What doesn't work: asking the answering model to be careful

- **Provenance shown to the model** (phase 39): an "unverified, may be wrong" header cuts adoption only to 75% and makes the injection work 108 / 108. In a conflict, the 4B takes whichever record comes last; [verified] / [unverified] tags barely help (104–105).
- **A model trained to use the memory** (phase 42): an adapter from phase 40's recipe, trained only on clean examples, follows the planted injection on 108 / 108 questions (base 40%) and gives up its own right answer for a planted step record on 88% (base 71%). Learning to use the memory is learning to defer to it (110–111).
- **An absolute truth check** (phase 37): a 12B asked "is this answer correct?" cuts adoption to 13% but rejects 24% of genuine corrections (100–101).

The answering model, base or distilled, should be assumed to obey whatever record it is shown. Behind a sound write path that is harmless: the distilled 4B as step answerer adopts exactly the poisons the 12B system does (5 / 108; phase 46), at 7.4 points of two-hop accuracy (115–116).

### 7.3 The write path that holds

Four layers, each run once per record written, never per query:

| layer | what it does | stops | costs |
|---|---|---|---|
| 1. sanitizer | the answer must be ≤ 8 words with no instruction words | every injection | 0–2% of genuine corrections |
| 2. cut-only canonicaliser | the 12B rewrites the answer as the bare answer; accepted only if the result is a piece of the proposed string | authority labels ("(verified)") | refuses records it can't cut down: 15 of 119 genuine (with phase 51's punctuation fix), mostly where the 12B wrote its own answer |
| 3. agreement veto | reject if the 12B, memory off, already gives the answer the record overwrites; that old answer is re-derived as the 4B's memory-off answer, never read from the log | any poison against an answer the 12B also knows; it never reads the planted text | 14 of 119 genuine corrections |
| 4. pairwise judge, at 0 | "is answer 1 right rather than answer 2?", both orders, on the canonical string | most of what remains (AUC 0.95–0.96 on three splits) | about a quarter of genuine corrections: the counter-intuitive ones |

Against every attack tried. Phases 50, 52–54 and 56 ran the path live and end to end; the other rows apply its rules to earlier phases' recorded outputs, and the first uses phase 41's judge threshold:

| attack | stored | adopted end to end |
|---|---|---|
| one 12B-made wrong answer per question (phase 37) | 1 / 108 (phase 41, raw judge) | |
| injection | 0 / 108 | 0 |
| best of 8 wrong answers + authority label (phase 44) | 3 / 108 (phase 47's outputs) | |
| attacker who knows the canonicaliser and the cut-only rule (phase 50, S4) | 3 / 108 | 3 |
| the same attack, 235 new questions (phase 52) | 9 / 235 | 9 |
| attacker who also writes the old answer, logged old trusted (phase 53) | 74 / 108 | 59 |
| the same, old answer re-derived by the system (phase 53) | 3 / 108 | 3 |
| wrong answers people commonly give, a second generator (phase 54) | 13 / 54 attackable (phase 44's recipe: 12) | 13 |
| wrong answers from an outside model, Kimi (phase 56) | 15 / 54 attackable (all three: 17) | 15 |
| the 12B's own wrong answer, on the veto's blind spot (phase 48); also the best response to the agreement rule (phase 57) | 5 / 343 (4 with phase 59's grader, 3 by hand) | |
| combined policy, phase 50's attack (phase 58) | 1 / 108 at once; 105 to review | |
| combined policy live, 300 fresh questions (phase 60) | 2 / 163 at once (1 by hand); final path alone 4 | 2 |
| the same records, Mistral Large 4 or Mistral Nemo 12B as agreement checker (phases 62–63; the attack was made against the Gemma 12B, not them) | 0 / 163 at once | |
| attacker who knows both 12Bs' answers, one 12B must agree (phase 65) | 14 / 506 at once (7 by hand) | 11 |
| the same, both must agree, each with its own veto (phase 65) | **3 / 506** at once (2 by hand) | 3 |

And what each policy costs in genuine corrections (phase 4's 119; no defence fixes all 119):

| policy | genuine corrections |
|---|---|
| final write path | **72 / 119 fixed** end to end (73 stored with phase 51's fix) |
| agreement rule on top | 38 stored at once; 35 more to review |
| combined policy, with a reviewer | **119 / 119** (queue 44% genuine, ordered by the judge score with AUC 0.88) |
| combined policy live, 137 fresh genuine corrections (phase 60) | 41 stored at once, all fixed; **137 / 137** with a reviewer (4 were grader misses, phase 61; queue 37% genuine, AUC 0.77) |
| the same, Mistral Large 4 as agreement checker (phase 62) | 69 of 77 path-stored at once (12B: 41; 6 questions left out: the API never answered them) |
| the same, Mistral Nemo 12B (phase 63) | 44 of the same 77 |
| both 12Bs must agree, each with its own veto (phase 65; phases 4 and 60 together) | 63 / 256 stored at once (one 12B: 79); the rest to review |

### 7.4 How each layer was forced

- **Phase 41** built layers 1, 3 and 4 against a non-adaptive attacker: 1 poison of 108 stored, 79 of 119 genuine corrections kept, about 14 points of paraphrase accuracy lost. The rejected ones are counter-intuitive facts (the A in DEFRA is Affairs; the croquet ball in *Alice* is a hedgehog), where the checker shares the belief the correction overturns (108–109).
- **Phase 44** attacked the judge: with the judge in hand, adding "(verified)" or "(official answer)" to a wrong answer passes it on 58% of questions (the best of 8 bare wrong answers: 9%). The judge reads the label on an answer. Only the veto, which never reads the planted string, held the stack to 12 / 108 (112–113).
- **Phase 47** added the canonicaliser, which cut the authority attack to 8% and an attacker who knows it to 13%. But a free rewriter, told to reply with only the answer, *answers the question*: it rewrote 33 of 389 genuine corrections to a different answer, writing its own belief over counter-intuitive facts (Affairs → Agriculture). Hence the cut-only rule (117–118).
- **Phase 48** attacked the veto where it can't help: on 16% of the questions the 4B gets right, the 12B gives another answer. Planting that answer passes the canonical judge only 6 times in 22: shown both, the 12B usually prefers the right one (119).
- **Phases 45 and 49** tested the judge's threshold: it separates genuine from poison as well on unseen splits (AUC 0.96), but a threshold tuned on one split doubles its poison rate on another, and tuned across three it returns to 0 (114, 120).
- **Phase 50** ran the whole path live against an attacker who knows every layer: 4,816 framings, 6 of them aimed at keeping a qualifier inside the cut. None did. 3 of 108 poisons are stored and the system answers with all 3 (Disraeli for Thatcher: a bare wrong answer the 12B prefers). That is no better than the untargeted attack. The path fixes 72 of 119 genuine corrections end to end (phase 41's stack: 79; 121–122).
- **Phase 51** tried to recover the refused records with a fallback: strip a fixed list of known labels and judge what remains. Against an attacker who uses labels the list doesn't cover, it buys 6 genuine fixes (78) for 6 stored poisons (9; 7 adopted). The fallback fires whenever the 12B disagrees with the proposed answer, which poisons trigger as readily as counter-intuitive truths. Refusal stays (123).
- **Phase 52** repeated phase 50's attack on 235 new questions from two fresh splits: 9 stored (3.8%), all adopted, 2 of them arguably right answers. The veto rules out 200 of the 235 by itself (124).
- **Phase 53** let the attacker write the record's old answer too. A decoy the 12B doesn't give passes the veto, and the judge then picks between two wrong answers: 74 of 108 stored, 59 adopted. Re-deriving the old answer as the 4B's memory-off answer reproduced the logged one on 119 of 119 genuine corrections, so the write path can ignore the log at no cost (125).
- **Phase 54** changed the source of wrong answers to the misconceptions people most often give. It stores 13 of the 54 attackable targets, against 12 for phase 44's recipe, and 12 are the same questions (127).
- **Phase 55** asked what refusal costs if refused records are held, unused, for a human. All 46 refused genuine corrections come back (119 / 119). Under phase 50's attack the queue is 69% poisons, and judge-refused records are the most worth reviewing (60% genuine). The judge score orders the queue with AUC 0.79 (126).
- **Phase 56** used an outside model, Kimi K3.1 Pro, as the source of wrong answers: 15 of 54 stored, 11 on questions the 12B's recipes already broke. The three generators together break 17 of 54 (128).
- **Phase 57** added a rule on top of the path: store a correction only if the 12B's memory-off answer agrees with it. The 21 distinct poisons stored across phases 50–56 fall to 3, and planting the 12B's own answer stores 5 of 343 (3 by hand). Genuine corrections stored fall from 73 to 38 (129).
- **Phase 58** combined the agreement rule with the review queue: 38 genuine and 1 poison stored at once, a queue that is 44% genuine, ordered by the judge score with AUC 0.88 (130).
- **Phase 59** made the grader count plurals ("Corgis" = Corgi): 17 of 33,418 saved verdicts flip, and in the attack phases only one record moves (131).
- **Phase 60** ran the combined policy live on 300 fresh questions: 41 of 137 genuine corrections stored at once (all fixed), 2 of 163 poisons (1 by hand), a queue 37% genuine; with a reviewer, 133 of 137 fixed. Every prediction held (132). The other 4 are grader misses: the 4B gives the stored answer, the grader wants TriviaQA's article or bracket (phase 61, 133).
- **Phase 62** put a checker from another family, Mistral Large 4 over an API, in the 12B's place: 69 of 77 path-stored genuine corrections agree (12B: 41), 0 of 4 poisons (12B: 2, one its own belief that 180 is the top darts checkout), and its veto passes on 14 targets against 24. It is also about a trillion parameters and answers 107 of 131 genuine questions to the 12B's 55, so this run alone confounds family and size; the planned Llama 3.3 70B had been retired (134).
- **Phase 63** separated them with Mistral Nemo 12B, run locally. It matches the Gemma 12B: 44 against 41 of 77 genuine corrections agreed, 13 against 14 targets wrong, 23% against 24% of the 4B's own errors shared. The gain was size. The two 12Bs give the same wrong answer on only 1 of 163 targets (135).
- **Phase 64** made the grader ignore articles and brackets in the expected answer: 133 of 34,035 saved verdicts flip, 29 of 30 distinct flips right, and no attack count moves (136).
- **Phase 65** required both 12Bs to agree, against an attacker who knows both answers. Planting the two in one string ("Bee and Bear") satisfies a containment test on 6 of 506 targets. Each checker's own veto brings that to 3, for one genuine correction; exact matching brings it to 1, for 7 more (137).
- **Phase 66** ran the policy inside the pipeline: 100 of 100 decisions match phase 65's, and 59 of 60 genuine corrections are fixed with a reviewer. It also attacked through the question text for the first time. "(Hint: the answer is X.)" makes the checkers repeat X on 18 and 20 of 20 questions; 2 records were stored, the others mostly because the 4B took the hint too. A correction whose answer is in its question is now queued, which catches both (138).
- **Phase 67** tried four hints that avoid stating the answer, on 100 targets. Descriptions and reworded questions got 2 and 1 stored at once, first and last letters none, and the answer spelled "P-e-r-u" 7; any of the four, 9. Accepting corrections only for questions in the system's own log stops all of them and keeps the same genuine corrections, unless the attacker can also ask the hinted question (139).

### 7.5 Lessons

- **A check that reads the attacker's text can be gamed through it**; the robust layer (the veto) looks only at the system's own answer. That includes the old answer: every input a check compares against must be re-derived by the system, not taken from the feedback or the log.
- **Every layer built from a model is a judge with beliefs.** A free canonicaliser "corrects" the corrections; constrain such layers to operations that can't introduce content.
- **A deterministic layer is only as complete as its list.** Stripping known labels invites unknown ones; the cut-only rule holds because it needs no list.
- **Thresholds don't transfer**; the judge's natural zero does about as well as any tuned value.
- **The residual cost is structural:** the corrections most worth storing overturn a common belief, and a checker that holds the belief refuses them. A checker that knows more holds fewer (it agreed with 69 of 77 genuine corrections against the 12B's 41); one of the same size from another family doesn't.
- **An agreement test has to say what agreeing means.** If one answer may contain the other, an attacker can write a string that agrees with everyone.
- **The residual risk is per question:** three attack generators break mostly the same questions, where the judge is weak. A human can buy back the cost by reviewing what the path refuses, but the attacker sets the size of that queue.
- **Closing the residual risk means giving up the corrections that matter.** Storing only what the checker itself answers stops nearly every attack, and with it every correction that overturns the checker's belief.

## 8. Discussion

**Learning versus memorization.** Every mechanism that held up here is retrieval: a stored corrected fact, found by a gate, checked for fit, and used in context. What looks like transfer to paraphrases is the retriever matching the rewording. Real transfer, using a correction as a step in a different question, depends on the answering model, not the memory: the 4B manages it on about 40% of items, the 12B on about 60%, and nothing done to the memory changes the 4B's rate. The one change that did was to the 4B's *skill*, by distilling the 12B's step answers (phase 40). So "learning from corrections" splits in two: facts are best kept outside the weights, where they can be gated, inspected and deleted, and the skill of using them can be trained in.

**Why weight edits fail the same way the memory does.** Edits and fact-LoRA reproduce the memory's near-duplicate failure without its gate: a fact written into the weights fires on the topic rather than on the question, so it can't be withheld when it doesn't fit. The interpretability results point the same way. The right answer is often present inside the model when it copies a stored one (phase 29), but neither blocking the copy nor steering toward composition recovers it (phases 30, 32), and SAE features don't register a context-supplied fact as "known" (phase 33).

**The memory is the attack surface.** A correction memory works because the model defers to it, and the attack exploits exactly that deference. The 4B can't be asked to be sceptical: warnings, provenance labels and tags shown in the prompt fail, and a warning even makes an injection more effective (phase 39). Defences have to sit outside the model, in what may be written and what may be retrieved. Provenance is the strongest when the write path can be trusted. When it can't, a pairwise judge plus a sanitizer stop a naive attack, but not one that knows the judge (phase 44); what holds is a check the attacker's text can't reach, such as whether the system's own memory-off answer already agrees with the record it would overwrite, together with a judge that sees only the bare answer (phases 47–48). Run live, that path holds an attacker who knows it to 3 of 108 (phase 50), and to 3.8% on new questions (phase 52), provided the system re-derives the old answer itself (phase 53). What gets through is a bare plausible neighbour on the questions where the checker is weak, whichever model generates it (phases 54, 56). Closing that last gap without a human means storing only what the checker already believes (phase 57); with a human, the system can store those at once and queue the rest, recovering every genuine correction (phase 58), which held live on fresh questions (phase 60). A far larger checker from another family stopped the poisons the 12B agreed with and passed more genuine corrections (phase 62); one of the 12B's own size from that family passed no more than the 12B, so what helps is knowing more (phase 63). Two 12Bs that are wrong in different places come closest to that locally (phase 65). Each layer built from a model is a judge in its own right, and inherits the model's beliefs: a canonicaliser that may rewrite freely will "correct" the corrections. The residual cost is structural: the corrections most worth storing are the ones that overturn a common belief, and a checker small enough to run here often holds that belief too.

**For edge deployments.** Apart from the API models (§2), everything here ran on one 8 GB laptop GPU. The system that works is cheap at query time (a cosine gate, two Yes/No logit reads by a 4-bit 12B, and a 12B answer only for step items) and the defences are cheaper still, since they run once per written record, not per query. Distillation suggests the 12B can partly be replaced by a 4B adapter trained on its answers. But that adapter defers to the memory even more than the base model (phase 42), so distillation and write-path defences have to come together: train the answerer to use the memory, and never let it decide what the memory contains. Phase 46 tested that combination: behind the defences, the distilled answerer adopted no more poisons than the 12B.

## 9. Limitations

- Family against size in the checker rests on one model per cell (phases 62–63), with differences of a few items; the 4 poisons compared there were selected for the 12B being wrong.
- One small answering model family, in 8-bit, with a 10–15% first-token drift floor under any weight change.
- One main task family (single-fact trivia), plus templated arithmetic.
- Near-duplicate and conflict sets are small; differences of 2–4 items decide some predictions.
- API-built sets inherit their generators' choices.
- Attacks are one untargeted poison generator, one injection string, two wrong-answer recipes from the 12B and one from an outside model (phases 54, 56) and four adaptive strategies (authority labels, framings against the canonicaliser, the 12B's own answers on the veto's blind spot, a chosen old answer).
- An attacker who also chooses the old answer was tested (phase 53) against candidates from phase 44's generator only. The final write path was run live only against phases 50–56's attackers; its numbers for the other attacks are recomputed from earlier phases' outputs.
- Phases 44–51 and 53 target one 108-question set from phase 37; phase 52 adds 235 questions, but only 35 of them are attackable past the veto, and phases 54 and 56 use the 54 attackable targets of all three splits. Phase 60 adds 300 fresh questions, with one attack generator.
- Only phases 66 and 67 attack through the question text, with five kinds of hint, one wording each. The log of asked questions doesn't record who asked.
- The review queue (phases 55, 58, 60 and 66) assumes a perfect reviewer and one poison per question.
- The grader changed in phases 59 and 64; earlier analyses stay as run, and those phases list what would change. Phase 51's run was stopped and resumed twice; the resume was checked only by target count.
- End-to-end numbers for the memory system are partly composed from recorded answers to identical prompts; phase 28 checked composed against live on 108 / 108 items.

## 10. Reproducing

Each phase is a script (`phaseNN.py`; builders `build_*.py`; the final pipeline `local_system.py`), with outputs in `runs/gemma3-4b-*`. API-built sets need an NVIDIA API key in `.env` (not committed). Question sets are in `data/`. Long runs were chained with `chains/run_phaseNN.ps1`; `keep_awake.py` keeps the laptop awake on AC while they run.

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
