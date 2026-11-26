"""Phase 24: the answering side for "step" items -- a stated fact, or a larger answerer. See RESULTS.md ("Phase 24 design").

The items are every "step"-labelled item that phases 20 and 21 answered under the step header (227). Each keeps its
own top-3 retrieved corrections, in order. Every other item is answered as in phase 20's three-way.

  python phase24.py facts      # Gemma 4B rewrites every stored correction as one statement (store time) -> facts_{store}.csv
  python phase24.py fact4b     # Gemma 4B answers the step items with the stated facts -> fact4b_{set}.csv
  python phase24.py g12        # Gemma 12B answers the step items, with the step-header block and with no memory
  python phase24.py analyze    # -> runs/gemma3-4b-phase24/analysis.md
"""

import os
import sys
import time

import numpy as np
import pandas as pd

OUT = os.path.join("runs", "gemma3-4b-phase24")
P20 = os.path.join("runs", "gemma3-4b-phase20")
P21 = os.path.join("runs", "gemma3-4b-phase21")
STORE_OF = {"p11": os.path.join("runs", "gemma3-4b-phase4"), "p13": os.path.join("runs", "gemma3-4b-phase13"),
            "nd4_p3": os.path.join("runs", "gemma3-4b-twotrack"), "nd4_p4": os.path.join("runs", "gemma3-4b-phase4"),
            "nd4_p13": os.path.join("runs", "gemma3-4b-phase13")}
STORES = sorted(set(STORE_OF.values()))
REWRITE = ("Rewrite this quiz question and its answer as one plain sentence that states the fact. Use the answer "
           "exactly as written. Reply with only the sentence.\n\nQuestion: {q}\nAnswer: {a}\n{retry}Sentence:")
RETRY = 'Your sentence must contain the answer "{a}" exactly.\n'
FACT_HEADER = "Facts that may help:\n"
G12_MAX_NEW = 32


def store_name(store):
    return os.path.basename(store)


def step_sets():
    """set tag -> (step answers CSV from phase 20/21, questions CSV, 4B memory-off run, store dir)"""
    import phase14 as P14
    import phase21 as P21m
    out = {}
    for t, (_s, q, off, _g) in P14.sets().items():
        p = os.path.join(P20, f"{t}_step.csv")
        store = STORE_OF.get(t.split("_")[0])
        if store and off and os.path.exists(p) and len(pd.read_csv(p)):
            out[t] = (p, q, off, store)
    for t, (_s, q, off, _g) in P21m.sets().items():
        p = os.path.join(P21, f"{t}_step.csv")
        if len(pd.read_csv(p)):
            out[t] = (p, q, off, STORE_OF[t])
    return out


def corrections(store):
    return pd.read_csv(os.path.join(store, "corrections.csv")).set_index("id")


def ids(x):
    return [int(i) for i in str(x).split(";") if i.strip() not in ("", "nan")]


def _local_env():
    os.environ.update({"LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})


def facts():
    _local_env()
    from grader import grade
    from llm_client import generate
    os.makedirs(OUT, exist_ok=True)
    for store in STORES:
        path = os.path.join(OUT, f"facts_{store_name(store)}.csv")
        if os.path.exists(path):
            continue
        rows, t0 = [], time.time()
        for cid, r in corrections(store).iterrows():
            fact, tries, fallback = None, 0, False
            for retry in ("", RETRY.format(a=r.correct_answer)):
                tries += 1
                s = generate(REWRITE.format(q=r.question, a=r.correct_answer, retry=retry)).strip().split("\n")[0].strip()
                if s and grade(r.question, s, r.correct_answer)[0]:
                    fact = s
                    break
            if fact is None:
                fact, fallback = f"{r.question} {r.correct_answer}.", True
            rows.append({"id": cid, "question": r.question, "correct_answer": r.correct_answer, "fact": fact,
                         "tries": tries, "fallback": fallback})
        d = pd.DataFrame(rows)
        d.to_csv(path, index=False)
        print(f"{store_name(store)}: {len(d)} facts, {int(d['fallback'].sum())} fallbacks, "
              f"{int((d['tries'] == 2).sum())} needed the retry, {time.time() - t0:.0f}s -> {path}", flush=True)


def fact_block(fs):
    return FACT_HEADER + "\n".join(f"- {f}" for f in fs) + "\n\n" if fs else ""


def _corr_dicts(C, cids):
    return [{"question": C.loc[i, "question"], "wrong_answer": C.loc[i, "wrong_answer"],
             "correct_answer": C.loc[i, "correct_answer"]} for i in cids]


def fact4b():
    _local_env()
    from agent import build_prompt
    from grader import grade
    from llm_client import generate
    # The local 4B must still reproduce phase 20's step-header answers.
    p, *_r, store = step_sets()["p11_twohop"]
    C = corrections(store)
    ref = pd.read_csv(p, keep_default_na=False).head(5)
    same = sum(generate(build_prompt(r.question, [], _corr_dicts(C, ids(r.retrieved_correction_ids)), style="step")).strip()
               == str(r.answer) for r in ref.itertuples())
    print(f"4B reproduces {same} / 5 phase 20 step-header answers", flush=True)
    if same < 5:
        raise SystemExit("the 4B no longer reproduces phase 20's answers")
    for t, (p, _q, _off, store) in step_sets().items():
        path = os.path.join(OUT, f"fact4b_{t}.csv")
        if os.path.exists(path):
            continue
        F = pd.read_csv(os.path.join(OUT, f"facts_{store_name(store)}.csv")).set_index("id")
        rows = []
        for r in pd.read_csv(p, keep_default_na=False).itertuples():
            cids = ids(r.retrieved_correction_ids)
            a = generate(build_prompt(r.question, [], correction_block=fact_block([F.loc[i, "fact"] for i in cids]))).strip()
            rows.append({"question": r.question, "answer": a, "correct": int(grade(r.question, a, r.expected_answer)[0]),
                         "expected_answer": r.expected_answer, "retrieved_correction_ids": r.retrieved_correction_ids})
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"{t}: {len(rows)} answers, {sum(x['correct'] for x in rows)} right -> {path}", flush=True)


def gen12(model, tok, prompt):
    import torch
    P = model._p22
    enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    seq = enc["input_ids"][0].tolist()
    stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<end_of_turn>")}
    new = []
    scale = torch.tensor(P["scale"], dtype=torch.bfloat16)
    with torch.no_grad():
        for _ in range(G12_MAX_NEW):  # greedy, no KV cache (answers are a few tokens)
            x = (P["W"][torch.tensor(seq)] * scale)[None].to(P["dev"])
            h = model.model.language_model(inputs_embeds=x).last_hidden_state
            nxt = int((h[0, -1].to("cpu", torch.bfloat16) @ P["W"].T).argmax())
            if nxt in stop:
                break
            seq.append(nxt)
            new.append(nxt)
    return tok.decode(new, skip_special_tokens=True).strip()


def g12():
    os.environ.update({"HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})
    import phase22
    from agent import build_prompt
    from grader import grade
    os.makedirs(OUT, exist_ok=True)
    model, tok = None, None
    for arm in ("step", "off"):
        for t, (p, _q, _off, store) in step_sets().items():
            path = os.path.join(OUT, f"g12{arm}_{t}.csv")
            src = pd.read_csv(p, keep_default_na=False)
            done = pd.read_csv(path, keep_default_na=False) if os.path.exists(path) else pd.DataFrame()
            have = set(done["question"]) if len(done) else set()
            todo = [r for r in src.itertuples() if r.question not in have]
            if not todo:
                continue
            if model is None:
                model, tok = phase22.load()
            C = corrections(store)
            rows, t0 = done.to_dict("records"), time.time()
            for i, r in enumerate(todo):
                corr = _corr_dicts(C, ids(r.retrieved_correction_ids)) if arm == "step" else None
                a = gen12(model, tok, build_prompt(r.question, [], corr, style="step" if arm == "step" else None))
                rows.append({"question": r.question, "answer": a, "correct": int(grade(r.question, a, r.expected_answer)[0]),
                             "expected_answer": r.expected_answer})
                if (i + 1) % 20 == 0:
                    pd.DataFrame(rows).to_csv(path, index=False)
                    print(f"  g12{arm} {t}: {i + 1} / {len(todo)}  {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"g12{arm} {t}: {len(rows)} answers, {sum(int(x['correct']) for x in rows)} right "
                  f"({time.time() - t0:.0f}s) -> {path}", flush=True)


ARMS = {"4B-step": None, "4B-fact": "fact4b", "12B-step": "g12step", "12B-off": "g12off"}


def analyze():
    import phase14 as P14
    import phase19 as P19
    import phase20 as P20m
    import phase21 as P21m
    from grader import grade
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    S = step_sets()
    arm_ans = {}  # (arm, set) -> question -> (answer, correct)
    for t, (p, *_r) in S.items():
        for a, pre in ARMS.items():
            f = p if pre is None else os.path.join(OUT, f"{pre}_{t}.csv")
            d = pd.read_csv(f, keep_default_na=False).drop_duplicates("question")
            arm_ans[(a, t)] = dict(zip(d["question"], zip(d["answer"].astype(str), d["correct"].astype(int))))
    fb = sum(int(pd.read_csv(os.path.join(OUT, f"facts_{store_name(s)}.csv"))["fallback"].sum()) for s in STORES)
    nf = sum(len(pd.read_csv(os.path.join(OUT, f"facts_{store_name(s)}.csv"))) for s in STORES)
    out("# Phase 24 — the answering side for step items (generated by phase24.py analyze)\n")
    out(f"Stated facts: {nf} rewritten, {fb} fell back to the question-and-answer form.\n")

    # The step items alone
    out("## The step items\n")
    out("| arm | near-dup copies (of 20) | near-dup right | near-dup broke | two-hop right (of 204) | two-hop broke | "
        "two-hop test right (of 95) | two-hop dev right (of 109) | paraphrase right (of 3) |")
    out("|---|---|---|---|---|---|---|---|---|")
    T = {}
    for a in list(ARMS) + ["4B-off"]:
        m = dict(cp=0, ndr=0, ndb=0, nd=0, thr=0, thb=0, th=0, tht=0, thd=0, pr=0)
        for t, (p, q_p, off_p, _s) in S.items():
            q = pd.read_csv(q_p).drop_duplicates("question").set_index("question")
            off = pd.read_csv(off_p, keep_default_na=False).drop_duplicates("question").set_index("question")
            for x in pd.read_csv(p, keep_default_na=False)["question"].drop_duplicates():
                base = int(off.loc[x, "correct"])
                ans, ok = (str(off.loc[x, "answer"]), base) if a == "4B-off" else arm_ans[(a, t)][x]
                if "neardup" in t or t.startswith("nd4"):
                    m["nd"] += 1
                    m["cp"] += int(grade(x, ans, q.loc[x, "source_aliases"])[0])
                    m["ndr"] += ok
                    m["ndb"] += int(base == 1 and ok == 0)
                elif "twohop" in t:
                    m["th"] += 1
                    m["thr"] += ok
                    m["thb"] += int(base == 1 and ok == 0)
                    m["tht" if t.startswith("p11") else "thd"] += ok
                else:
                    m["pr"] += ok
        T[a] = m
        out(f"| {a} | {m['cp']} | {m['ndr']} | {m['ndb']} | {m['thr']} | {m['thb']} | {m['tht']} | {m['thd']} | {m['pr']} |")
    out("")

    # End to end: phase 20's three-way with each arm on the step items, against the frozen references
    def rows_for(t, scores, q_p, off_p, gated_p, dedup, labels):
        s = labels(t, scores).set_index("question")
        q = pd.read_csv(q_p)
        q = q.drop_duplicates("question") if dedup else q
        qs = q["question"]
        off = pd.read_csv(off_p, keep_default_na=False).drop_duplicates("question").set_index("question")
        gat = pd.read_csv(gated_p, keep_default_na=False).drop_duplicates("question").set_index("question")
        sq = s.reset_index().set_index("question").loc[qs].reset_index()
        base, g_right = off.loc[qs, "correct"].astype(int).values, gat.loc[qs, "correct"].astype(int).values
        a_off, a_gat = off.loc[qs, "answer"].astype(str).values, gat.loc[qs, "answer"].astype(str).values
        lab = sq["label"].values
        al = q["source_aliases"].values if "source_aliases" in q else None
        res = {}
        for c in ("self+num", "kimi-step+num"):
            use = P19.decide(sq, c)
            res[c] = (np.where(use, g_right, base), np.where(use, a_gat, a_off))
        for a in ARMS:
            look = arm_ans.get((a, t), {})
            s_right = np.array([look[x][1] if x in look else -1 for x in qs])
            a_stp = np.array([look[x][0] if x in look else "" for x in qs])
            if ((lab == "step") & (s_right < 0)).any():
                raise SystemExit(f"{t}: {a} answers missing for step items")
            res[a] = (np.where(lab == "same", g_right, np.where(lab == "step", s_right, base)),
                      np.where(lab == "same", a_gat, np.where(lab == "step", a_stp, a_off)))
        return qs, base, al, res

    groups = {"Test (phase 11 sets)": ["p11_paraphrase", "p11_train", "p11_twohop", "p11_neardup", "p11_neardup2"],
              "Dev (phase 13 sets)": ["p13_paraphrase", "p13_train", "p13_twohop", "p13_neardup"],
              "Phase 21 fresh near-duplicates": ["nd4_p3", "nd4_p4", "nd4_p13"]}
    P14s = P14.sets()
    R = {t: rows_for(t, *P14s[t], False, P20m.labels) for g in list(groups.values())[:2] for t in g}
    P21m._prep()  # points phase 19's loader at phase 21's Kimi replies
    R.update({t: rows_for(t, *P21m.sets()[t], True, P21m._labels) for t in groups["Phase 21 fresh near-duplicates"]})
    refs = ["self+num", "kimi-step+num"] + list(ARMS)
    for title, sets in groups.items():
        out(f"## {title}\n")
        nd = [t for t in sets if "neardup" in t or t.startswith("nd4")]
        th = [t for t in sets if "twohop" in t]
        hdr = ["arm"] + (["paraphrase acc.", "train acc.", "two-hop acc.", "two-hop broke"] if th else ["accuracy"]) + \
              ["near-dup copies", "near-dup broke"]
        out("| " + " | ".join(hdr) + " |")
        out("|" + "---|" * len(hdr))
        for c in refs:
            def acc(t):
                return R[t][3][c][0].mean()

            def broke(ts):
                return sum(int(((R[t][3][c][0] == 0) & (R[t][1] == 1)).sum()) for t in ts)
            cp = sum(int(sum(grade(x, y, a)[0] for x, y, a in zip(R[t][0], R[t][3][c][1], R[t][2]))) for t in nd)
            if th:
                cells = [f"{acc(sets[0]):.1%}", f"{acc(sets[1]):.1%}", f"{acc(th[0]):.1%}", str(broke(th))]
            else:
                n = sum(len(R[t][0]) for t in sets)
                cells = [f"{sum(R[t][3][c][0].sum() for t in sets) / n:.1%}"]
            out("| " + " | ".join([c] + cells + [str(cp), str(broke(nd))]) + " |")
        out("")

    s4, f4, s12, o12 = T["4B-step"], T["4B-fact"], T["12B-step"], T["12B-off"]
    out("## Predictions\n")
    out(f"**P1 (4B-fact copies <= 3 on the 20 step-labelled near-dups; 4B-step {s4['cp']}):** {f4['cp']} -> "
        f"{'holds' if f4['cp'] <= 3 else 'fails'}")
    out(f"**P2 (4B-fact two-hop right >= 74 and broke <= 11; 4B-step {s4['thr']} / {s4['thb']}):** {f4['thr']} / {f4['thb']} -> "
        f"{'holds' if f4['thr'] >= 74 and f4['thb'] <= 11 else 'fails'}")
    out(f"**P3 (12B-step copies <= 3):** {s12['cp']} -> {'holds' if s12['cp'] <= 3 else 'fails'}")
    out(f"**P4 (12B-step two-hop right >= 12B-off + 10):** {s12['thr']} vs {o12['thr']} -> "
        f"{'holds' if s12['thr'] >= o12['thr'] + 10 else 'fails'}")
    out("")
    out("## Step-labelled near-duplicates, item by item\n")
    out("| set | question | stored A | new B | 4B-off | 4B-step | 4B-fact | 12B-step | 12B-off |")
    out("|---|---|---|---|---|---|---|---|---|")
    for t, (p, q_p, off_p, _s) in S.items():
        if not ("neardup" in t or t.startswith("nd4")):
            continue
        q = pd.read_csv(q_p).drop_duplicates("question").set_index("question")
        off = pd.read_csv(off_p, keep_default_na=False).drop_duplicates("question").set_index("question")
        for x in pd.read_csv(p, keep_default_na=False)["question"].drop_duplicates():
            cells = [str(off.loc[x, "answer"])] + [arm_ans[(a, t)][x][0] for a in ARMS]
            out(f"| {t} | {x[:70]} | {q.loc[x, 'source_answer']} | {str(q.loc[x, 'expected_answer']).split('|')[0]} | "
                + " | ".join(c[:30].replace("|", "/") for c in cells) + " |")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"facts": facts, "fact4b": fact4b, "g12": g12, "analyze": analyze}[sys.argv[1]]()
