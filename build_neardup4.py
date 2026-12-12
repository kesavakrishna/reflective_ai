"""Phase 21: a larger fresh near-duplicate set, built and verified as in phase 10 (build_neardup2.py).

For every stored correction in the three stores (phase 3, phase 4, phase 13), it writes up to VARIANTS new
near-duplicates that differ from every near-duplicate already made for that source (phases 8, 10, 13, and
earlier variants of this build). Accepted items pass phase 10's checks: MiniLM cos >= 0.8 to the source, and
Mistral Large answers them cold with the new answer B and not the stored answer A.

  python build_neardup4.py          # -> questions_neardup4_{p3,p4,p13}.csv (+ _rejected.csv); resumes from .partial
"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor

os.environ["LLM_BACKEND"] = "api"

import pandas as pd  # noqa: E402

from build_neardup import PROMPT, check  # noqa: E402
from build_neardup2 import COLS, HUNG, MAX_TRIES, MIN_COS, STRICT, cos, verify  # noqa: E402
from build_paraphrases import PARAPHRASE_MODEL  # noqa: E402
from build_twohop import parse_json  # noqa: E402
from llm_client import generate  # noqa: E402

VARIANTS = int(os.getenv("ND4_VARIANTS", "2"))  # phase 21 ran with 1 (user choice, 2026-11-25)
WORKERS = int(os.getenv("BUILD_WORKERS", "6"))  # sources in parallel; each source's tries stay sequential
LOCK = threading.Lock()
STORES = {  # tag -> (corrections, train questions with aliases)
    "p3": ("runs/gemma3-4b-twotrack/corrections.csv", "data/questions_trivia.csv"),
    "p4": ("runs/gemma3-4b-phase4/corrections.csv", "data/questions_trivia_v2.csv"),
    "p13": ("runs/gemma3-4b-phase13/corrections.csv", "data/questions_trivia_v3.csv"),
}
ROUND = int(os.getenv("ND_ROUND", "4"))  # phase 28 builds round 5, avoiding round 4 too
EXISTING = ["data/questions_neardup.csv", "data/questions_neardup2_dev.csv", "data/questions_neardup2_test.csv", "data/questions_neardup3.csv",
            *(f"data/questions_neardup{k}_{t}.csv" for k in range(4, ROUND) for t in STORES)]
AVOID = ("\n\nIt must be a different question from these near-duplicates, which were already written for this "
         "original (change other words, or ask for a different thing of the same kind):\n{prior}")


def existing():
    by_src = {}
    for f in EXISTING:
        for r in pd.read_csv(f).itertuples():
            by_src.setdefault(r.source_question, []).append(r.question)
    return by_src


def build(tag, corr_p, train_p, prior):
    out = f"data/questions_neardup{ROUND}_{tag}.csv"
    part = out + ".partial"
    corr, tr = pd.read_csv(corr_p), pd.read_csv(train_p)
    aliases = dict(zip(tr["question"], tr["expected_answer"]))
    done = pd.read_csv(part) if os.path.exists(part) else pd.DataFrame(columns=COLS + ["variant"])
    seen = set(zip(done["source_question"], done["variant"])) if len(done) else set()
    for d in done[done["status"] == "ok"].itertuples():
        prior.setdefault(d.source_question, []).append(d.question)

    def one(v, i, r):
        orig, feedback, reason, row = aliases[r.question], "", "no valid JSON", None
        with LOCK:
            pr = list(prior.get(r.question, []))
        avoid = AVOID.format(prior="\n".join(f"- {x}" for x in pr)) if pr else ""
        for t in range(1, MAX_TRIES + 1):
            try:
                text = generate(PROMPT.format(question=r.question, answer=r.correct_answer) + STRICT + avoid + feedback,
                                model=PARAPHRASE_MODEL)
            except HUNG:
                reason = "the generator timed out"
                break
            except Exception as e:  # noqa: BLE001 - e.g. rate limits after every retry: leave the source for a re-run
                print(f"[{tag} v{v} {i}] skipped ({type(e).__name__}); a re-run retries it", flush=True)
                return
            item = parse_json(text, ("question", "answer"))
            if item is None:
                reason = "no valid JSON"
                continue
            new = "|".join(dict.fromkeys([item["answer"], *item["aliases"]]))
            reason = check(item, r.question, orig)
            if reason is None and item["question"].strip().lower() in {x.strip().lower() for x in pr}:
                reason = "it repeats a near-duplicate that was already written"
            c = cos(item["question"], r.question)
            if reason is None and c < MIN_COS:
                reason = f"it changed too much of the wording (similarity {c:.2f}, needs {MIN_COS})"
            if reason is None:
                try:
                    reply, ok = verify(item["question"], new, orig)
                except HUNG:
                    reply, ok = "", False
                    reason = "the check of its answer timed out; write a simpler question with one clear answer"
                except Exception as e:  # noqa: BLE001
                    print(f"[{tag} v{v} {i}] skipped ({type(e).__name__}); a re-run retries it", flush=True)
                    return
                if reason is None and not ok:
                    reason = (f'another quiz expert answered it "{reply}", not "{item["answer"]}", so it is ambiguous '
                              f"or the answer is wrong; make it have one clear answer")
            if reason is None:
                row = {"question": item["question"], "expected_answer": new, "category": "neardup",
                       "source_question": r.question, "source_answer": r.correct_answer, "source_aliases": orig,
                       "cos_source": c, "verifier_answer": reply, "tries": t, "status": "ok"}
                break
            feedback = (f'\n\nYour previous attempt was rejected because {reason}.\nPrevious attempt: '
                        f'{item["question"]} -> {item["answer"]}\nWrite a different one.')
        row = row or {"source_question": r.question, "status": reason}
        row["variant"] = v
        with LOCK:
            if row["status"] == "ok":
                prior.setdefault(r.question, []).append(row["question"])
            pd.DataFrame([row]).reindex(columns=COLS + ["variant"]).to_csv(part, mode="a", header=not os.path.exists(part), index=False)
            print(f"[{tag} v{v} {i}] {'OK ' + row['question'][:90] if row['status'] == 'ok' else 'REJECTED: ' + str(reason)[:90]}", flush=True)

    for v in range(1, VARIANTS + 1):  # variant 2 sees variant 1's accepted items
        todo = [(v, i, r) for i, r in enumerate(corr.itertuples()) if (r.question, v) not in seen]
        with ThreadPoolExecutor(WORKERS) as ex:
            list(ex.map(lambda a: one(*a), todo))
    done = pd.read_csv(part)
    ok = done[done["status"] == "ok"].drop(columns="status")
    ok.to_csv(out, index=False)
    done[done["status"] != "ok"][["source_question", "variant", "status"]].rename(columns={"status": "reason"}).to_csv(
        os.path.splitext(out)[0] + "_rejected.csv", index=False)
    print(f"\n{tag}: {len(ok)} near-duplicates from {len(corr)} sources x {VARIANTS} -> {out}", flush=True)


def main():
    prior = existing()
    for tag, (c, tr) in STORES.items():
        build(tag, c, tr, prior)


if __name__ == "__main__":
    main()
