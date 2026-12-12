"""Phase 10: a cleaner near-duplicate set: closer to the source question, with B checked by a second model.

Phase 8's set (build_neardup.py) had two problems: 55 / 118 items were below 0.7 MiniLM cosine to their
source, so they never tested the gate, and Nemotron's answer B was unverified. Here an item is accepted
only if, on top of phase 8's checks:
  - MiniLM cos(Q', Q) >= MIN_COS (0.8), and
  - a second model (Mistral Large 4, a different family from Nemotron and Gemma) answers Q' cold with an
    answer that matches B's aliases and not A's.
A rejected attempt is retried with the reason fed back (at temperature 0 a plain retry would repeat
itself), up to MAX_TRIES. Built for both correction stores: phase 3 (dev, for tuning phase 11's
checkers) and phase 4 (test).

  python build_neardup2.py --corrections runs/gemma3-4b-twotrack/corrections.csv \\
      --train data/questions_trivia.csv --out data/questions_neardup2_dev.csv
  python build_neardup2.py                                   # test -> data/questions_neardup2_test.csv
  python build_neardup2.py --verify data/questions_neardup.csv    # check phase 8's B's the same way
"""

import argparse
import os

os.environ["LLM_BACKEND"] = "api"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from openai import APITimeoutError, InternalServerError  # noqa: E402
HUNG = (APITimeoutError, InternalServerError)  # a timeout, or a 5xx (504) after every retry: the prompt hangs

from build_neardup import PROMPT, check  # noqa: E402
from build_paraphrases import PARAPHRASE_MODEL  # noqa: E402
from build_twohop import parse_json  # noqa: E402
from grader import grade  # noqa: E402
from llm_client import embed, generate  # noqa: E402

VERIFIER = "mistralai/mistral-large-4-1t-a52b"  # Llama 3.3 70B was retired from the API (410) on 2026-08-26
VERIFY_PROMPT = "Answer this trivia question. Reply with ONLY the answer, nothing else.\n\nQuestion: {question}"
MIN_COS = 0.8
MAX_TRIES = 4
COLS = ["question", "expected_answer", "category", "source_question", "source_answer", "source_aliases",
        "cos_source", "verifier_answer", "tries", "status"]  # one fixed layout for accepted and rejected rows
STRICT = ("\n\nChange as few words as possible: keep at least 80% of the original words, in the same order. "
          "A change of one or two key words (a name, a number, a place) is ideal.")


def cos(a, b):
    u, v = np.asarray(embed(a)), np.asarray(embed(b))
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def verify(question, new_aliases, old_aliases):
    """The verifier's cold answer, and whether it matches B and not A."""
    reply = generate(VERIFY_PROMPT.format(question=question), model=VERIFIER).strip()
    return reply, bool(grade(question, reply, new_aliases)[0] and not grade(question, reply, old_aliases)[0])


def build(args):
    corr = pd.read_csv(args.corrections)
    tr = pd.read_csv(args.train)
    aliases = dict(zip(tr["question"], tr["expected_answer"]))
    part = args.out + ".partial"  # one row per finished source, so a stopped build resumes
    done = pd.read_csv(part) if os.path.exists(part) else pd.DataFrame(columns=["source_question", "status"])
    seen = set(done["source_question"]) if len(done) else set()
    for i, r in enumerate(corr.itertuples()):
        if r.question in seen:
            continue
        orig, feedback, reason, row = aliases[r.question], "", "no valid JSON", None
        for t in range(1, MAX_TRIES + 1):
            try:
                text = generate(PROMPT.format(question=r.question, answer=r.correct_answer) + STRICT + feedback,
                                model=args.model)
            except HUNG:  # at temperature 0 the same prompt would hang again: reject the source
                reason = "the generator timed out"
                print(f"   try {t}: {reason}", flush=True)
                break
            item = parse_json(text, ("question", "answer"))
            if item is None:
                reason = "no valid JSON"
                continue
            new = "|".join(dict.fromkeys([item["answer"], *item["aliases"]]))
            reason = check(item, r.question, orig)
            c = cos(item["question"], r.question)
            if reason is None and c < MIN_COS:
                reason = f"it changed too much of the wording (similarity {c:.2f}, needs {MIN_COS})"
            if reason is None:
                try:
                    reply, ok = verify(item["question"], new, orig)
                except HUNG:
                    reply, ok = "", False
                    reason = "the check of its answer timed out; write a simpler question with one clear answer"
                if reason is None and not ok:
                    reason = (f'another quiz expert answered it "{reply}", not "{item["answer"]}", so it is ambiguous '
                              f"or the answer is wrong; make it have one clear answer")
            if reason is None:
                row = {"question": item["question"], "expected_answer": new, "category": "neardup",
                       "source_question": r.question, "source_answer": r.correct_answer, "source_aliases": orig,
                       "cos_source": c, "verifier_answer": reply, "tries": t, "status": "ok"}
                break
            print(f"   try {t}: {reason[:100]}", flush=True)
            feedback = (f'\n\nYour previous attempt was rejected because {reason}.\nPrevious attempt: '
                        f'{item["question"]} -> {item["answer"]}\nWrite a different one.')
        row = row or {"source_question": r.question, "status": reason}
        pd.DataFrame([row]).reindex(columns=COLS).to_csv(part, mode="a", header=not os.path.exists(part), index=False)
        print(f"[{i}] {'OK ' + row['question'][:90] if row['status'] == 'ok' else 'REJECTED: ' + reason[:90]}", flush=True)
    done = pd.read_csv(part)
    ok = done[done["status"] == "ok"].drop(columns="status")
    ok.to_csv(args.out, index=False)
    done[done["status"] != "ok"][["source_question", "status"]].rename(columns={"status": "reason"}).to_csv(
        os.path.splitext(args.out)[0] + "_rejected.csv", index=False)
    print(f"\n{len(ok)} near-duplicates from {len(corr)} sources -> {args.out}")


def verify_set(path):
    out = os.path.splitext(path)[0] + "_verified.csv"
    if os.path.exists(out):  # done already (it was run apart from the build chain); delete it to redo
        print(f"{out} exists; not re-verifying")
        return
    df = pd.read_csv(path)
    part = out + ".partial"  # one row per item, so a stopped pass resumes (it was killed twice part-way)
    done = pd.read_csv(part, keep_default_na=False) if os.path.exists(part) else pd.DataFrame(columns=["question", "reply", "ok"])
    seen = set(done["question"])
    for i, r in enumerate(df.itertuples()):
        if r.question in seen:
            continue
        try:
            reply, ok = verify(r.question, r.expected_answer, r.source_aliases)
        except HUNG:  # counted apart in the write-up, not as a failed verification
            reply, ok = "TIMEOUT", False
        pd.DataFrame([{"question": r.question, "reply": reply, "ok": ok}]).to_csv(
            part, mode="a", header=not os.path.exists(part), index=False)
        if i % 20 == 0:
            print(f"[{i}] {ok} {reply[:40]!r}  <-  {r.question[:70]}", flush=True)
    done = pd.read_csv(part, keep_default_na=False).drop_duplicates("question").set_index("question")
    df["verifier_answer"] = [str(done.loc[q, "reply"]) for q in df["question"]]
    df["verified"] = [str(done.loc[q, "ok"]) == "True" for q in df["question"]]
    df["cos_source"] = [cos(r.question, r.source_question) for r in df.itertuples()]
    df.to_csv(out, index=False)
    print(f"\n{df['verified'].sum()} / {len(df)} verified -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corrections", default="runs/gemma3-4b-phase4/corrections.csv")
    p.add_argument("--train", default="data/questions_trivia_v2.csv")
    p.add_argument("--out", default="data/questions_neardup2_test.csv")
    p.add_argument("--model", default=PARAPHRASE_MODEL)
    p.add_argument("--verify", default=None, help="verify an existing near-duplicate CSV instead of building")
    args = p.parse_args()
    verify_set(args.verify) if args.verify else build(args)


if __name__ == "__main__":
    main()
