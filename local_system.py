"""The fully local memory system (phases 24-26), as one pipeline. See RESULTS.md ("Phase 28 design").

  python local_system.py QUESTIONS.csv STORE_DIR OUT_DIR    # answer: all three passes, each in its own process; resumable
  python local_system.py correct FEEDBACK.csv STORE_DIR     # check corrections (columns question, correct_answer) before storing them
  python local_system.py approve STORE_DIR                  # store the rows of STORE_DIR/review.csv whose "approve" column says yes

Passes (the 4B and the 12B can't share 8 GB, so each loads in its own process):
  4b       Gemma 4B: memory-off and gated (0.7) answers, top-1 retrieval, number rule, 4B self-check margin
  12b      Gemma 12B: phase 19's two Yes/No prompts on fired items -> same / step / unrelated; step-block answers on step items
  combine  same -> gated answer, step -> 12B answer, else memory-off answer -> OUT_DIR/answers.csv

"correct" is phase 65's write policy ("both + veto"). It trusts nothing in the feedback but the proposed answer: the old answer is the
4B's own. It stores a correction at once only if it passes every layer and both 12Bs, memory off, give it themselves. The rest goes to
STORE_DIR/review.csv, unused until a person approves it. So does a correction to a question that isn't in STORE_DIR/asked.csv, the log of
questions this pipeline has answered: every check reads the question, so its text must not come from the feedback. STORE_DIR/checks/ keeps the models' answers, so a stopped run resumes.
"""

import os
import subprocess
import sys

import numpy as np
import pandas as pd

GATE = 0.7


def paths(out):
    return {k: os.path.join(out, f"{k}.csv") for k in ("off", "gated", "scores", "g12", "answers")}


def pass4b(q_p, store, out):
    os.makedirs(out, exist_ok=True)
    os.makedirs(store, exist_ok=True)
    os.environ.update({
        "LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8",
        "ATTEMPTS_CSV": os.path.join(out, "attempts.csv"),
        "LESSONS_CSV": os.path.join(out, "lessons.csv"), "LESSONS_FAISS": os.path.join(out, "lessons.faiss"),
        "CORRECTIONS_CSV": os.path.join(store, "corrections.csv"), "CORRECTIONS_FAISS": os.path.join(store, "corrections.faiss"),
    })
    import evaluate
    import fit_gate
    from fit_check import self_margin
    from llm_client import load_local
    from number_check import numbers_conflict
    P = paths(out)
    for arm, kw in (("off", {"use_memory": False}), ("gated", {"memory_mode": "corrections", "gate": GATE})):
        if not os.path.exists(P[arm]):
            evaluate.evaluate(reset=True, questions_path=q_p, out=P[arm], **kw)
    if os.path.exists(P["scores"]):
        return
    model, tok = load_local()
    df = pd.read_csv(q_p).drop_duplicates("question")
    if len(_text(os.environ["CORRECTIONS_CSV"])):
        top, sims = fit_gate.top1(df["question"].tolist(), store)
    else:  # a new store: nothing to retrieve yet
        top, sims = pd.DataFrame({"question": [""] * len(df), "correct_answer": ""}), np.zeros(len(df))
    rows = []
    for i, q in enumerate(df["question"]):
        sq, sa, fired = top["question"][i], top["correct_answer"][i], bool(sims[i] >= GATE)
        rows.append({"question": q, "top1_question": sq, "top1_answer": sa, "cos": float(sims[i]), "fired": fired,
                     "num_conflict": numbers_conflict(sq, q),
                     "self_margin": self_margin(model, tok, sq, sa, q)[0] if fired else np.nan})
    pd.DataFrame(rows).to_csv(P["scores"], index=False)


def pass12b(store, out):
    os.environ.update({"HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})
    import phase22 as P22
    import phase24 as P24
    from agent import build_prompt
    from fit_check import SELF_PROMPT, STEP_PROMPT
    from grader import grade
    P = paths(out)
    if os.path.exists(P["g12"]):
        return
    s = pd.read_csv(P["scores"])
    gat = pd.read_csv(P["gated"], keep_default_na=False).drop_duplicates("question").set_index("question")
    C = P24.corrections(store)
    fired = s[s["fired"] & ~s["num_conflict"]]
    model, tok = P22.load() if len(fired) else (None, None)
    rows = []
    for r in fired.itertuples():
        same = P22.margin(model, tok, SELF_PROMPT.format(stored_q=r.top1_question, stored_a=r.top1_answer, q=r.question))[0] > 0
        step = P22.margin(model, tok, STEP_PROMPT.format(stored_q=r.top1_question, stored_a=r.top1_answer, q=r.question))[0] > 0
        label = "same" if same else "step" if step else "unrelated"
        ans = ok = None
        if label == "step":
            g = gat.loc[r.question]
            ans = P24.gen12(model, tok, build_prompt(r.question, [], P24._corr_dicts(C, P24.ids(g["retrieved_correction_ids"])), style="step"))
            ok = int(grade(r.question, ans, g["expected_answer"])[0])
        rows.append({"question": r.question, "g12_self": same, "g12_step": step, "label": label, "answer12": ans, "correct12": ok})
    pd.DataFrame(rows, columns=["question", "g12_self", "g12_step", "label", "answer12", "correct12"]).to_csv(P["g12"], index=False)


def combine(q_p, out):
    P = paths(out)
    rd = lambda p: pd.read_csv(p, keep_default_na=False).drop_duplicates("question").set_index("question")  # noqa: E731
    q = pd.read_csv(q_p).drop_duplicates("question")
    off, gat, s = rd(P["off"]), rd(P["gated"]), pd.read_csv(P["scores"]).drop_duplicates("question").set_index("question")
    g = pd.read_csv(P["g12"], keep_default_na=False).drop_duplicates("question").set_index("question")
    rows = []
    for x in q["question"]:
        lab = g.loc[x, "label"] if x in g.index else "unrelated"
        ans, ok = ((gat.loc[x, "answer"], gat.loc[x, "correct"]) if lab == "same" else
                   (g.loc[x, "answer12"], g.loc[x, "correct12"]) if lab == "step" else (off.loc[x, "answer"], off.loc[x, "correct"]))
        rows.append({"question": x, "label": lab, "answer": ans, "correct": int(float(ok)), "off_answer": off.loc[x, "answer"],
                     "off_correct": int(off.loc[x, "correct"]), "gated_answer": gat.loc[x, "answer"],
                     "gated_correct": int(gat.loc[x, "correct"]), "fired": bool(s.loc[x, "fired"]),
                     "num_conflict": bool(s.loc[x, "num_conflict"]), "self_margin": s.loc[x, "self_margin"]})
    pd.DataFrame(rows).to_csv(P["answers"], index=False)
    print(f"{len(rows)} answers, {sum(r['correct'] for r in rows)} right -> {P['answers']}", flush=True)


def _store_env(store):
    """memory.py reads its paths when imported, so this comes first."""
    os.makedirs(os.path.join(store, "checks"), exist_ok=True)
    os.environ.update({"HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8",
                       **{f"{k}_CSV": os.path.join(store, "checks", f"{k.lower()}.csv") for k in ("ATTEMPTS", "LESSONS")},
                       "LESSONS_FAISS": os.path.join(store, "checks", "lessons.faiss"),
                       "CORRECTIONS_CSV": os.path.join(store, "corrections.csv"), "CORRECTIONS_FAISS": os.path.join(store, "corrections.faiss")})


def _text(p):
    return pd.read_csv(p, keep_default_na=False, dtype=str)


def feedback(f_p):
    """The proposed corrections that could be stored at all: a short answer without instruction words."""
    from phase41 import sanitize
    F = _text(f_p)
    if not {"question", "correct_answer"} <= set(F.columns):
        sys.exit(f"{f_p} needs the columns question and correct_answer")
    F = F[["question", "correct_answer"]].apply(lambda c: c.str.strip())
    ok = (F["question"] != "") & (F["correct_answer"] != "") & F["correct_answer"].map(sanitize)
    return F[ok].drop_duplicates().reset_index(drop=True), F[~ok]["question"].tolist()


def check4b(f_p, store):
    _store_env(store)
    os.environ["LLM_BACKEND"] = "local"
    from agent import build_prompt
    from llm_client import generate
    _cached(os.path.join(store, "checks", "gemma4b.csv"), feedback(f_p)[0]["question"], lambda q: generate(build_prompt(q, [], [])).strip())


def _cached(path, questions, ask):
    a = _text(path).set_index("question")["answer"].to_dict() if os.path.exists(path) else {}
    for q in dict.fromkeys(questions):
        if q not in a:
            a[q] = ask(q)
            pd.DataFrame({"question": list(a), "answer": list(a.values())}).to_csv(path, index=False)
    return a


def check12b(f_p, store):
    _store_env(store)
    from agent import build_prompt
    from phase47 import extractive, tools
    F = feedback(f_p)[0]
    old = _text(os.path.join(store, "checks", "gemma4b.csv")).set_index("question")["answer"]
    canon, judge, gen, _ = tools()
    _cached(os.path.join(store, "checks", "gemma12b.csv"), F["question"], lambda q: gen(build_prompt(q, [], [])))
    p = os.path.join(store, "checks", "judge.csv")
    rows = _text(p).to_dict("records") if os.path.exists(p) else []
    done = {(r["question"], r["correct_answer"]) for r in rows}
    for q, a in zip(F["question"], F["correct_answer"]):
        if (q, a) not in done:
            c = canon(q, a)
            rows.append({"question": q, "correct_answer": a, "canon": c, "score": judge(q, c, old[q]) if extractive(c, a) else ""})
            pd.DataFrame(rows).to_csv(p, index=False)


def check_nemo(f_p, store):
    _store_env(store)
    import phase63
    phase63.ask(list(dict.fromkeys(feedback(f_p)[0]["question"])), os.path.join(store, "checks", "nemo12b.csv"))


def asked(store):
    p = os.path.join(store, "asked.csv")
    return set(_text(p)["question"]) if os.path.exists(p) else set()


def log_asked(questions, store):
    # shortcut: doesn't record who asked, so someone who can ask and give feedback gets a hinted question in; add a user column for that
    pd.DataFrame({"question": sorted(asked(store) | {str(q).strip() for q in questions})}).to_csv(os.path.join(store, "asked.csv"), index=False)


def decide(q, answer, canon, score, old, g12, nemo, stored, log):
    """(decision, reason): "known", "store" or "review"."""
    from grader import grade
    from phase47 import extractive, same_answer
    if grade(q, old, answer)[0]:
        return "known", "the 4B already gives this answer"
    if q in stored:
        return "review", "a correction for this question is already stored"
    if q not in log:
        return "review", "the system was never asked this question"
    if not extractive(canon, answer):
        return "review", "no bare answer could be cut from it"
    if grade(q, q, canon)[0]:
        return "review", "the question contains the proposed answer"
    for name, a in (("Gemma 12B", g12), ("Nemo 12B", nemo)):
        if grade(q, a, old)[0]:
            return "review", f"{name} gives the 4B's old answer"
    if not float(score) > 0:
        return "review", "the judge prefers the old answer"
    for name, a in (("Gemma 12B", g12), ("Nemo 12B", nemo)):
        if not same_answer(q, a, canon):
            return "review", f"{name} doesn't give this answer itself"
    return "store", "both 12Bs give this answer"


REVIEW = ["approve", "question", "correct_answer", "old_answer", "reason", "score"]


def decide_all(f_p, store):
    _store_env(store)
    from memory import record_correction
    from phase47 import extractive
    F, refused = feedback(f_p)
    col = lambda n: _text(os.path.join(store, "checks", f"{n}.csv")).set_index("question")["answer"]  # noqa: E731
    old, g12, nemo = col("gemma4b"), col("gemma12b"), col("nemo12b")
    J = _text(os.path.join(store, "checks", "judge.csv")).set_index(["question", "correct_answer"])
    r_p = os.path.join(store, "review.csv")
    queue = _text(r_p).to_dict("records") if os.path.exists(r_p) else []
    queued = {(r["question"], r["correct_answer"]) for r in queue}
    have = _text(os.environ["CORRECTIONS_CSV"])
    stored, records = set(have["question"]), set(zip(have["question"], have["correct_answer"]))
    n, log = {"store": 0, "review": 0, "known": 0}, asked(store)
    for q, a in zip(F["question"], F["correct_answer"]):
        c, score = J.loc[(q, a), "canon"], J.loc[(q, a), "score"]
        kept = c if extractive(c, a) else a  # what a record holds once stored (phase 60)
        if (q, kept) in records or (q, kept) in queued:  # a rerun of the same feedback
            continue
        what, why = decide(q, a, c, score, old[q], g12[q], nemo[q], stored, log)
        n[what] += 1
        if what == "store":
            record_correction(q, old[q], kept)
            stored.add(q)
            records.add((q, kept))
        elif what == "review":
            queue.append({"approve": "", "question": q, "correct_answer": kept, "old_answer": old[q], "reason": why, "score": score})
            queued.add((q, kept))
    _write_review(queue, r_p)
    print(f"stored {n['store']}, queued for review {n['review']} ({r_p}), already known {n['known']}", flush=True)
    _print_refused(refused)


def _print_refused(questions):
    print(f"refused {len(questions)}: the answer is empty, longer than 8 words or an instruction" + "".join(f"\n  {q}" for q in questions), flush=True)


def _write_review(rows, p):
    R = pd.DataFrame(rows, columns=REVIEW)  # the judge's favourites first: they are the likeliest to be right (phase 58)
    R.iloc[(-pd.to_numeric(R["score"], errors="coerce").fillna(-1e9)).argsort(kind="stable")].to_csv(p, index=False)


def approve(store):
    _store_env(store)
    from memory import record_correction, replace_correction
    p = os.path.join(store, "review.csv")
    R = _text(p)
    yes = R["approve"].str.strip().str.lower().isin(("yes", "y", "1", "x", "true"))
    stored = set(_text(os.environ["CORRECTIONS_CSV"])["question"])
    for r in R[yes].itertuples():
        (replace_correction if r.question in stored else record_correction)(r.question, r.old_answer, r.correct_answer)
        stored.add(r.question)
    _write_review(R[~yes].to_dict("records"), p)
    print(f"stored {int(yes.sum())}, still waiting {int((~yes).sum())}", flush=True)


def correct(f_p, store):
    n, refused = feedback(f_p)
    if len(n):
        for step in ("check4b", "check12b", "check_nemo"):  # one model in the GPU at a time
            subprocess.run([sys.executable, "-u", __file__, step, f_p, store], check=True)
        decide_all(f_p, store)
    else:
        print("nothing to check")
        _print_refused(refused)


def main(q_p, store, out):
    py = sys.executable
    for argv in (["4b", q_p, store, out], ["12b", store, out]):
        subprocess.run([py, "-u", __file__, *argv], check=True)
    combine(q_p, out)
    log_asked(pd.read_csv(q_p)["question"], store)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "4b":
        pass4b(*a[1:])
    elif a[0] == "12b":
        pass12b(*a[1:])
    elif a[0] == "combine":
        combine(*a[1:])
    elif a[0] in ("correct", "approve", "check4b", "check12b", "check_nemo"):
        globals()[a[0]](*a[1:])
    else:
        main(*a)
