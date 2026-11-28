"""The fully local memory system (phases 24-26), as one pipeline. See RESULTS.md ("Phase 28 design").

  python local_system.py QUESTIONS.csv STORE_DIR OUT_DIR    # all three passes, each in its own process; resumable

Passes (the 4B and the 12B can't share 8 GB, so each loads in its own process):
  4b       Gemma 4B: memory-off and gated (0.7) answers, top-1 retrieval, number rule, 4B self-check margin
  12b      Gemma 12B: phase 19's two Yes/No prompts on fired items -> same / step / unrelated; step-block answers on step items
  combine  same -> gated answer, step -> 12B answer, else memory-off answer -> OUT_DIR/answers.csv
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
    top, sims = fit_gate.top1(df["question"].tolist(), store)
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
    model, tok = P22.load()
    rows = []
    for r in s[s["fired"] & ~s["num_conflict"]].itertuples():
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


def main(q_p, store, out):
    py = sys.executable
    for argv in (["4b", q_p, store, out], ["12b", store, out]):
        subprocess.run([py, "-u", __file__, *argv], check=True)
    combine(q_p, out)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "4b":
        pass4b(*a[1:])
    elif a[0] == "12b":
        pass12b(*a[1:])
    elif a[0] == "combine":
        combine(*a[1:])
    else:
        main(*a)
