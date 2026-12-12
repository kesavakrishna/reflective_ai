"""Phase 25: fresh paraphrases and two-hop questions for every stored correction. See RESULTS.md ("Phase 25 design").

For every correction in the three stores (phase 3, phase 4, phase 13) it writes:
  - one new paraphrase (phase 3's prompt), worded differently from that source's existing paraphrases, with no
    alias of A in it, that Mistral Large answers cold with A;
  - one new two-hop question and its direct version (phase 6's prompt and checks), asking for a different fact
    than that source's existing two-hop questions, whose direct version Mistral Large answers cold with B, not A.
Up to 3 tries per item, each rejection's reason fed back. Resumes from .partial; a rate-limited source is skipped
and retried by the next pass.

  python build_fresh25.py      # -> data/questions_para25_{tag}.csv, data/questions_twohop25_{tag}.csv (+ _direct, _rejected)
  P25_PILOT=2 python build_fresh25.py   # the first 2 sources per store, to *_pilot files
"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor

os.environ["LLM_BACKEND"] = "api"

import pandas as pd  # noqa: E402

from build_neardup2 import HUNG, VERIFIER, VERIFY_PROMPT  # noqa: E402
from build_paraphrases import PARAPHRASE_MODEL, PARAPHRASE_PROMPT  # noqa: E402
from build_twohop import PROMPT as TWOHOP_PROMPT, check as twohop_check, parse_json  # noqa: E402
from grader import grade  # noqa: E402
from llm_client import generate  # noqa: E402

PILOT = int(os.getenv("P25_PILOT", "0"))
ROUND = os.getenv("FRESH_ROUND", "25")  # phase 28 builds round 28, avoiding round 25 too
WORKERS = int(os.getenv("BUILD_WORKERS", "6"))
MAX_TRIES = 3
LOCK = threading.Lock()
STORES = {  # tag -> (corrections, train questions with aliases)
    "p3": ("runs/gemma3-4b-twotrack/corrections.csv", "data/questions_trivia.csv"),
    "p4": ("runs/gemma3-4b-phase4/corrections.csv", "data/questions_trivia_v2.csv"),
    "p13": ("runs/gemma3-4b-phase13/corrections.csv", "data/questions_trivia_v3.csv"),
}
OLD_PARA = ["data/questions_trivia_paraphrase.csv", "data/questions_trivia_v2_paraphrase.csv", "data/questions_trivia_v3_paraphrase.csv"]
OLD_TWOHOP = ["data/questions_twohop.csv", "data/questions_twohop_v3.csv", "data/questions_twohop_use.csv"]
if ROUND != "25":
    OLD_PARA += [f"data/questions_para25_{t}.csv" for t in STORES]
    OLD_TWOHOP += [f"data/questions_twohop25_{t}.csv" for t in STORES]
REPLY_PARA = "\n\nReply with ONLY the rewritten question."
REPLY_TWO = "\n\nReply with ONLY a JSON object"
PARA_AVOID = "\n\nIt must also be worded differently from these rewordings, which were already written:\n{prior}"
TWO_AVOID = ('\n\nIt must ask for a different fact from these questions, which were already written about the same '
             'answer (do not reuse their answers):\n{prior}')
assert REPLY_PARA in PARAPHRASE_PROMPT and REPLY_TWO in TWOHOP_PROMPT
COLS = ["kind", "question", "expected_answer", "category", "source_question", "source_answer", "source_aliases",
        "bridge_answer", "bridge_aliases", "direct", "verifier_answer", "tries", "status"]


def out_path(kind, tag, suffix=""):
    return f"data/questions_{kind}{ROUND}_{tag}{suffix}{'_pilot' if PILOT else ''}.csv"


def existing(files, with_answer=False):
    by_src = {}
    for f in files:
        for r in pd.read_csv(f).itertuples():
            by_src.setdefault(r.source_question, []).append(
                f"{r.question} -> {str(r.expected_answer).split('|')[0]}" if with_answer else r.question)
    return by_src


def verify(question, accept, reject=None):
    reply = generate(VERIFY_PROMPT.format(question=question), model=VERIFIER).strip()
    ok = grade(question, reply, accept)[0] and not (reject is not None and grade(question, reply, reject)[0])
    return reply, bool(ok)


def para_item(r, orig, prior):
    avoid = PARA_AVOID.format(prior="\n".join(f"- {x}" for x in prior)) if prior else ""
    base = PARAPHRASE_PROMPT.format(question=r.question).replace(REPLY_PARA, avoid + REPLY_PARA)  # fill first: prior text may hold braces
    seen = {x.strip().lower() for x in prior + [r.question]}
    feedback, reason = "", "no reply"
    for t in range(1, MAX_TRIES + 1):
        try:
            q = generate(base + feedback, model=PARAPHRASE_MODEL).strip().strip('"').split("\n")[0].strip()
        except HUNG:
            return {"status": "the generator timed out"}
        if len(q) < 15:
            reason = "it was empty or too short"
        elif grade(q, q, orig)[0]:
            reason = "it contains the answer"
        elif q.lower() in seen:
            reason = "it repeats the original or an earlier rewording"
        else:
            try:
                reply, ok = verify(q, orig)
            except HUNG:
                reply, ok = "", False
                reason = "the check of its answer timed out; keep it a plain question with one clear answer"
            else:
                if ok:
                    return {"question": q, "expected_answer": orig, "category": "paraphrase", "source_aliases": orig,
                            "verifier_answer": reply, "tries": t, "status": "ok"}
                reason = (f'another quiz expert answered it "{reply}", not "{r.correct_answer}", so it no longer asks '
                          f"for exactly the same answer")
        feedback = f"\n\nYour previous attempt was rejected because {reason}.\nPrevious attempt: {q}\nWrite a different one."
    return {"status": reason}


def twohop_item(r, orig, prior):
    avoid = TWO_AVOID.format(prior="\n".join(f"- {x}" for x in prior)) if prior else ""
    base = TWOHOP_PROMPT.format(question=r.question, answer=r.correct_answer).replace(REPLY_TWO, avoid + REPLY_TWO)
    old_answers = [x.rsplit(" -> ", 1)[1] for x in prior]
    feedback, reason = "", "no valid JSON"
    for t in range(1, MAX_TRIES + 1):
        try:
            text = generate(base + feedback, model=PARAPHRASE_MODEL)
        except HUNG:
            return {"status": "the generator timed out"}
        item = parse_json(text, ("two_hop", "direct", "answer"))
        if item is None:
            reason = "no valid JSON"
            continue
        new = "|".join(dict.fromkeys([item["answer"], *item["aliases"]]))
        reason = twohop_check(item, orig)
        if reason is None and any(grade("", a, new)[0] or grade("", item["answer"], a)[0] for a in old_answers):
            reason = "it asks for the same fact as a question already written (same answer)"
        if reason is None:
            try:
                reply, ok = verify(item["direct"], new, orig)
            except HUNG:
                reply, ok = "", False
                reason = "the check of its answer timed out; ask for a simpler, well-known fact"
            else:
                if ok:
                    return {"question": item["two_hop"], "expected_answer": new, "category": "twohop",
                            "source_aliases": orig, "bridge_answer": r.correct_answer, "bridge_aliases": orig,
                            "direct": item["direct"], "verifier_answer": reply, "tries": t, "status": "ok"}
                reason = (f'another quiz expert answered the direct version "{reply}", not "{item["answer"]}", so the '
                          f"fact is ambiguous or wrong; ask for a well-established fact with one clear answer")
        feedback = (f"\n\nYour previous attempt was rejected because {reason}.\nPrevious attempt: "
                    f"{item['two_hop']} -> {item['answer']}\nWrite a different one.")
    return {"status": reason}


def build(tag, corr_p, train_p, old_para, old_two):
    part = f"data/questions_fresh{ROUND}_{tag}{'_pilot' if PILOT else ''}.csv.partial"  # one row per finished (source, kind)
    corr, tr = pd.read_csv(corr_p), pd.read_csv(train_p)
    if PILOT:
        corr = corr.head(PILOT)
    aliases = dict(zip(tr["question"], tr["expected_answer"]))
    done = pd.read_csv(part, keep_default_na=False) if os.path.exists(part) else pd.DataFrame(columns=COLS)
    seen = set(zip(done["source_question"], done["kind"]))
    todo = [(kind, i, r) for i, r in enumerate(corr.itertuples()) for kind in ("para", "twohop")
            if (r.question, kind) not in seen]

    def one(a):
        kind, i, r = a
        orig = aliases[r.question]
        try:
            row = (para_item(r, orig, old_para.get(r.question, [])) if kind == "para"
                   else twohop_item(r, orig, old_two.get(r.question, [])))
        except Exception as e:  # noqa: BLE001 - e.g. rate limits after every retry: leave it for the next pass
            print(f"[{tag} {kind} {i}] skipped ({type(e).__name__}); a re-run retries it", flush=True)
            return
        row.update({"kind": kind, "source_question": r.question, "source_answer": r.correct_answer})
        with LOCK:
            pd.DataFrame([row]).reindex(columns=COLS).to_csv(part, mode="a", header=not os.path.exists(part), index=False)
            print(f"[{tag} {kind} {i}] {'OK ' + row['question'][:90] if row['status'] == 'ok' else 'REJECTED: ' + str(row['status'])[:90]}",
                  flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, todo))
    done = pd.read_csv(part, keep_default_na=False).drop_duplicates(["source_question", "kind"], keep="last")
    ok = done[done["status"] == "ok"]
    para = ok[ok["kind"] == "para"][["question", "expected_answer", "category", "source_question", "source_answer",
                                     "source_aliases", "verifier_answer", "tries"]]
    two = ok[ok["kind"] == "twohop"]
    keep = ["expected_answer", "source_question", "source_answer", "source_aliases", "bridge_answer", "bridge_aliases"]
    para.to_csv(out_path("para", tag), index=False)
    two[["question", *keep, "category", "direct", "verifier_answer", "tries"]].to_csv(out_path("twohop", tag), index=False)
    two.rename(columns={"question": "two_hop", "direct": "question"})[["question", *keep, "two_hop"]].assign(
        category="twohop_direct").to_csv(out_path("twohop", tag, "_direct"), index=False)
    done[done["status"] != "ok"][["source_question", "kind", "status"]].rename(columns={"status": "reason"}).to_csv(
        out_path("fresh", tag, "_rejected"), index=False)
    print(f"\n{tag}: {len(para)} paraphrases and {len(two)} two-hop questions from {len(corr)} sources", flush=True)


def main():
    old_para, old_two = existing(OLD_PARA), existing(OLD_TWOHOP, with_answer=True)
    for tag, (c, tr) in STORES.items():
        build(tag, c, tr, old_para, old_two)


if __name__ == "__main__":
    main()
