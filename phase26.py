"""Phase 26: a fully local system -- the 12B as fit checker and as answerer for "step" items. See RESULTS.md ("Phase 26 design").

Labels come from phase 22's 12B margins (both phase 19 prompts) instead of Kimi; everything else is phase 24's system.

  python phase26.py count      # how many 12B-labelled step items still need a 12B answer
  python phase26.py g12        # Gemma 12B step answers for those items (resumable) -> runs/gemma3-4b-phase26/g12step_{set}.csv
  python phase26.py analyze    # -> runs/gemma3-4b-phase26/analysis.md
"""

import os
import shutil
import sys
import time

import numpy as np
import pandas as pd

import phase24 as P24

OUT = os.path.join("runs", "gemma3-4b-phase26")
LAB = os.path.join(OUT, "labels")
P25D = os.path.join("runs", "gemma3-4b-phase25")
P25_STORES = {"p3": os.path.join("runs", "gemma3-4b-twotrack"), "p4": os.path.join("runs", "gemma3-4b-phase4"),
              "p13": os.path.join("runs", "gemma3-4b-phase13")}
GROUPS = {"Test (phase 11 sets)": ["p11_paraphrase", "p11_train", "p11_twohop", "p11_neardup", "p11_neardup2"],
          "Dev (phase 13 sets)": ["p13_paraphrase", "p13_train", "p13_twohop", "p13_neardup"],
          "Phase 21 fresh near-duplicates": ["nd4_p3", "nd4_p4", "nd4_p13"],
          "Phase 25 fresh paraphrases and two-hop": [f"{k}25_{t}" for k in ("para", "twohop") for t in P25_STORES]}


def sets():
    """set -> (scores, questions, off run, gated run, store, dedup, earlier 12B step answers, earlier 4B step run)"""
    import phase14 as P14
    import phase21 as P21
    import phase25 as P25
    out = {}
    for t, (s, q, off, gat) in {**P14.sets(), **P21.sets()}.items():
        if any(t in g for g in list(GROUPS.values())[:3]):
            step = os.path.join(P24.P21 if t.startswith("nd4") else P24.P20, f"{t}_step.csv")
            out[t] = (s, q, off, gat, P24.STORE_OF.get(t) or P24.STORE_OF[t.split("_")[0]], t.startswith("nd4"), os.path.join(P24.OUT, f"g12step_{t}.csv"), step)
    for t, (s, q, off, gat) in P25.sets().items():
        out[t] = (s, q, off, gat, P25_STORES[t.split("_")[1]], True, os.path.join(P25D, f"g12step_{t}.csv"),
                  os.path.join(P25D, f"{t}_step.csv"))
    return out


def prep():
    """One label directory for phase 19's loader: every Kimi reply, plus the 12B's margins as Yes/No replies."""
    import phase19 as P19
    import phase22 as P22
    os.makedirs(LAB, exist_ok=True)
    key = ["stored_question", "question"]
    for pn in P19.PROMPTS:
        k = pd.concat([pd.read_csv(os.path.join(d, f"replies_kimi_{pn}.csv"), keep_default_na=False)
                       for d in (P19.OUT, os.path.join("runs", "gemma3-4b-phase21"), P25D)]).drop_duplicates(key)
        k.to_csv(os.path.join(LAB, f"replies_kimi_{pn}.csv"), index=False)
        m = pd.read_csv(os.path.join(P22.OUT, f"margins_{pn}.csv"), keep_default_na=False).drop_duplicates(key)
        m[["stored_question", "stored_answer", "question", "reply", "sec"]].to_csv(os.path.join(LAB, f"replies_g12_{pn}.csv"), index=False)
    shutil.copy(os.path.join(P19.OUT, "frontier.txt"), LAB)
    open(os.path.join(LAB, "models.txt"), "w").write(P22.G12 + "\n" + open(os.path.join(P19.OUT, "frontier.txt")).read().strip() + "\n")
    P19.OUT = LAB


def labels(scores, who):
    import phase19 as P19
    s = P19.load("", scores)
    fired, ok = s["fired"].values.astype(bool), ~s["num_conflict"].values.astype(bool)
    same = fired & ok & (s[f"{who}-self"] == True).values  # noqa: E712 - "missing" / None are not Yes
    step = fired & ok & (s[f"{who}-step"] == True).values & ~same  # noqa: E712
    s["label"] = np.where(same, "same", np.where(step, "step", "unrelated"))
    if (fired & ((s[f"{who}-self"] == "missing") | (s[f"{who}-step"] == "missing")).values).any():
        raise SystemExit(f"{scores}: {who} replies missing for fired items")
    return s


def _read(p):
    return pd.read_csv(p, keep_default_na=False).drop_duplicates("question")


def answers12(t):
    """question -> (answer, correct) from every 12B step pass so far."""
    d = {}
    for p in (sets()[t][6], os.path.join(OUT, f"g12step_{t}.csv")):
        if os.path.exists(p):
            x = _read(p)
            d.update(zip(x["question"], zip(x["answer"].astype(str), x["correct"].astype(int))))
    return d


def todo():
    """set -> 12B-labelled step items with no 12B answer yet, as rows of the gated run (question, expected, ids)."""
    prep()
    out, bad = {}, 0
    for t, (scores, _q, _off, gat, *_r, step_p) in sets().items():
        s = labels(scores, "g12")
        g = _read(gat).set_index("question")
        if os.path.exists(step_p):  # self-check: the gated run retrieves the same corrections the step runs used
            st = _read(step_p)
            bad += sum(P24.ids(g.loc[x, "retrieved_correction_ids"]) != P24.ids(i)
                       for x, i in zip(st["question"], st["retrieved_correction_ids"]))
        have = answers12(t)
        need = [x for x in s.loc[s["label"] == "step", "question"].drop_duplicates() if x not in have]
        out[t] = g.loc[need].reset_index()
    assert bad == 0, f"{bad} step items retrieved different corrections in the gated run"
    return out


def count():
    T = todo()
    for t, d in T.items():
        print(f"{t}: {len(d)}")
    print(f"total: {sum(len(d) for d in T.values())}")


def g12():
    os.environ.update({"HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})
    import phase22
    from agent import build_prompt
    from grader import grade
    os.makedirs(OUT, exist_ok=True)
    model, tok = None, None
    for t, d in todo().items():
        if not len(d):
            continue
        if model is None:
            model, tok = phase22.load()
        path = os.path.join(OUT, f"g12step_{t}.csv")
        rows = _read(path).to_dict("records") if os.path.exists(path) else []
        C, t0 = P24.corrections(sets()[t][4]), time.time()
        for i, r in enumerate(d.itertuples()):
            corr = P24._corr_dicts(C, P24.ids(r.retrieved_correction_ids))
            a = P24.gen12(model, tok, build_prompt(r.question, [], corr, style="step"))
            rows.append({"question": r.question, "answer": a, "correct": int(grade(r.question, a, r.expected_answer)[0]),
                         "expected_answer": r.expected_answer})
            if (i + 1) % 20 == 0:
                pd.DataFrame(rows).to_csv(path, index=False)
                print(f"  {t}: {i + 1} / {len(d)}  {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"g12step {t}: {len(d)} new answers ({time.time() - t0:.0f}s) -> {path}", flush=True)


def analyze():
    import phase19 as P19
    from grader import grade
    prep()
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    arms = ["self+num", "Kimi system", "local system"]
    R = {}
    for t, (scores, q_p, off_p, gat_p, _st, dedup, *_r) in sets().items():
        q = pd.read_csv(q_p)
        q = q.drop_duplicates("question") if dedup else q
        qs = q["question"]
        off, gat = _read(off_p).set_index("question"), _read(gat_p).set_index("question")
        base, g_right = off.loc[qs, "correct"].astype(int).values, gat.loc[qs, "correct"].astype(int).values
        a_off, a_gat = off.loc[qs, "answer"].astype(str).values, gat.loc[qs, "answer"].astype(str).values
        look = answers12(t)
        res = {}
        for c, who in (("self+num", None), ("Kimi system", "kimi"), ("local system", "g12")):
            s = labels(scores, who or "kimi").set_index("question").loc[qs].reset_index()
            if who is None:
                use = P19.decide(s, c)
                res[c] = (np.where(use, g_right, base), np.where(use, a_gat, a_off), use & s["fired"].values)
                continue
            lab = s["label"].values
            if any(x not in look for x, l in zip(qs, lab) if l == "step"):
                raise SystemExit(f"{t}: 12B answers missing for {who} step items; run phase26.py g12")
            s_r = np.array([look.get(x, ("", -1))[1] for x in qs])
            s_a = np.array([look.get(x, ("", -1))[0] for x in qs])
            res[c] = (np.where(lab == "same", g_right, np.where(lab == "step", s_r, base)),
                      np.where(lab == "same", a_gat, np.where(lab == "step", s_a, a_off)), (lab != "unrelated") & s["fired"].values)
        alias = q["bridge_aliases"].values if "bridge_aliases" in q else (q["source_aliases"].values if "source_aliases" in q else None)
        R[t] = (qs.values, base, alias, res)

    def is_nd(t):
        return "neardup" in t or t.startswith("nd4")

    out("# Phase 26 — a fully local system: the 12B as checker and answerer (generated by phase26.py analyze)\n")
    out("Copies: near-duplicates, the answer contains the stored answer; two-hop, it contains the bridge answer.\n")
    A = {}
    for title, ts in GROUPS.items():
        out(f"## {title}\n")
        out("| arm | " + " | ".join(ts) + " | near-dup copies | near-dup broke | two-hop broke | two-hop copies |")
        out("|---|" + "---|" * (len(ts) + 4))
        for c in arms:
            acc = [R[t][3][c][0].mean() for t in ts]
            cp = lambda f: sum(int(sum(grade(x, y, a)[0] for x, y, a in zip(R[t][0], R[t][3][c][1], R[t][2]))) for t in ts if f(t))  # noqa: E731
            br = lambda f: sum(int(((R[t][3][c][0] == 0) & (R[t][1] == 1)).sum()) for t in ts if f(t))  # noqa: E731
            th = lambda t: "twohop" in t  # noqa: E731
            row = dict(acc=dict(zip(ts, acc)), ndc=cp(is_nd), ndb=br(is_nd), thb=br(th), thc=cp(th))
            A[(title, c)] = row
            out(f"| {c} | " + " | ".join(f"{a:.1%}" for a in acc) + f" | {row['ndc']} | {row['ndb']} | {row['thb']} | {row['thc']} |")
        out("")

    def pooled(title, c, kind):
        ts = [t for t in GROUPS[title] if t.startswith(kind)]
        return sum(R[t][3][c][0].sum() for t in ts) / sum(len(R[t][0]) for t in ts)

    test, dev, p21, p25 = GROUPS
    th = [(A[(test, c)]["acc"]["p11_twohop"], A[(dev, c)]["acc"]["p13_twohop"], pooled(p25, c, "twohop")) for c in arms[1:]]
    pa = [(A[(test, c)]["acc"]["p11_paraphrase"], pooled(p25, c, "para")) for c in arms[1:]]
    out("## Predictions\n")
    ok1 = all(abs(a - b) <= 0.03 for a, b in zip(*th))
    out(f"**P1 (local two-hop within 3 points of the Kimi system on test / dev / phase 25):** "
        f"{' / '.join(f'{b:.1%} vs {a:.1%}' for a, b in zip(*th))} -> {'holds' if ok1 else 'fails'}")
    ok2 = all(abs(a - b) <= 0.01 for a, b in zip(*pa))
    out(f"**P2 (local paraphrase within 1 point of the Kimi system on test / phase 25):** "
        f"{' / '.join(f'{b:.1%} vs {a:.1%}' for a, b in zip(*pa))} -> {'holds' if ok2 else 'fails'}")
    loc, ref = A[(p21, "local system")], A[(p21, "self+num")]
    ndb = {c: sum(A[(g, c)]["ndb"] for g in (test, dev, p21)) for c in arms}
    ok3 = loc["ndc"] <= 10 and ndb["local system"] <= ndb["self+num"]
    out(f"**P3 (phase 21 copies <= 10, self+num {ref['ndc']}; near-dup broke over test+dev+phase 21 <= self+num's):** "
        f"{loc['ndc']} copies; broke {ndb['local system']} vs {ndb['self+num']} (Kimi system {ndb['Kimi system']}) -> "
        f"{'holds' if ok3 else 'fails'}")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"count": count, "g12": g12, "analyze": analyze}[sys.argv[1]]()
