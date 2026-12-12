"""Phase 21: every fit check so far, on a larger fresh near-duplicate set. See RESULTS.md ("Phase 21 design").

The set is build_neardup4.py's questions_neardup4_{p3,p4,p13}.csv, one per correction store. Nothing is tuned.

  python phase21.py gpu p4        # Gemma: off and gated runs, then top-1 / gate / self-check scores (one store per process)
  python phase21.py kimi          # Kimi K3.1 Pro, phase 19's two prompts, on every fired item (resumable; re-run to fill gaps)
  python phase21.py step p4       # Gemma: step-header answers for the items labelled "step" (phase 20)
  python phase21.py analyze       # -> runs/gemma3-4b-phase21/analysis.md
"""

import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

OUT = os.path.join("runs", "gemma3-4b-phase21")
GATE = 0.7
STORES = {"p3": os.path.join("runs", "gemma3-4b-twotrack"), "p4": os.path.join("runs", "gemma3-4b-phase4"),
          "p13": os.path.join("runs", "gemma3-4b-phase13")}
WORKERS = int(os.getenv("P19_WORKERS", "6"))


def qfile(tag):
    return f"data/questions_neardup4_{tag}.csv"


def sets():
    """tag -> (scores CSV, questions CSV, off run, gated run), in phase14.sets()'s layout."""
    return {f"nd4_{t}": (os.path.join(OUT, f"scores_{t}.csv"), qfile(t), os.path.join(OUT, f"{t}_off.csv"),
                         os.path.join(OUT, f"{t}_gated.csv")) for t in STORES}


def _env(tag):
    os.makedirs(OUT, exist_ok=True)
    store = STORES[tag]
    os.environ.update({
        "LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8",
        "ATTEMPTS_CSV": os.path.join(OUT, f"attempts_{tag}.csv"),
        "LESSONS_CSV": os.path.join(OUT, "lessons.csv"), "LESSONS_FAISS": os.path.join(OUT, "lessons.faiss"),
        "CORRECTIONS_CSV": os.path.join(store, "corrections.csv"), "CORRECTIONS_FAISS": os.path.join(store, "corrections.faiss"),
    })
    return store


def gpu(tag):
    store = _env(tag)
    import evaluate
    import fit_gate
    from fit_check import self_margin
    from llm_client import load_local
    scores, q_p, off_p, gated_p = sets()[f"nd4_{tag}"]
    for arm, p, kw in (("off", off_p, {"use_memory": False}), ("gated", gated_p, {"memory_mode": "corrections", "gate": GATE})):
        if not os.path.exists(p):
            print(f"\n##### {tag} / {arm} #####", flush=True)
            evaluate.evaluate(reset=True, questions_path=q_p, out=p, **kw)
    if os.path.exists(scores):
        return
    model, tok = load_local()  # cached: the same instance evaluate used
    df = pd.read_csv(q_p)
    top, sims = fit_gate.top1(df["question"].tolist(), store)
    fired = sims >= GATE
    rows = []
    for i, r in enumerate(df.itertuples()):
        m, first = self_margin(model, tok, top["question"][i], top["correct_answer"][i], r.question) if fired[i] else (np.nan, "")
        rows.append({"question": r.question, "top1_id": int(top["id"][i]), "top1_question": top["question"][i],
                     "top1_answer": top["correct_answer"][i], "cos": float(sims[i]), "fired": bool(fired[i]),
                     "own": r.source_question == top["question"][i], "self_margin": m, "self_first_token": first})
    pd.DataFrame(rows).to_csv(scores, index=False)
    print(f"{tag}: {len(rows)} scored, gate fired on {fired.sum()} -> {scores}", flush=True)


def kimi():
    import phase19 as P19
    items = {}
    for t, (scores, *_r) in sets().items():
        if os.path.exists(scores):
            s = pd.read_csv(scores)
            for r in s[s["fired"]].itertuples():
                items[(r.top1_question, r.top1_answer, r.question)] = None
    items = list(items)
    lock = threading.Lock()
    m = P19.frontier()
    for pn in P19.PROMPTS:
        path = os.path.join(OUT, f"replies_{P19.short(m)}_{pn}.csv")
        done = pd.read_csv(path, keep_default_na=False) if os.path.exists(path) else pd.DataFrame(
            columns=["stored_question", "stored_answer", "question", "reply", "sec"])
        have = set(zip(done["stored_question"], done["question"]))
        todo = [it for it in items if (it[0], it[2]) not in have]
        rows = done.to_dict("records")
        print(f"{P19.short(m)} {pn}: {len(todo)} to ask ({len(have)} done)", flush=True)
        t0 = time.time()

        def one(it):
            try:
                reply, dt = P19.ask(m, pn, *it)
            except Exception as e:  # noqa: BLE001 - skipped; a re-run asks it again
                print(f"  failed ({type(e).__name__}), will retry on re-run: {it[2][:60]}", flush=True)
                return
            with lock:
                rows.append({"stored_question": it[0], "stored_answer": it[1], "question": it[2], "reply": reply, "sec": dt})
                if len(rows) % 50 == 0:
                    pd.DataFrame(rows).to_csv(path, index=False)
                    print(f"  {pn}: {len(rows)} / {len(items)}  {time.time() - t0:.0f}s", flush=True)

        with ThreadPoolExecutor(WORKERS) as ex:
            list(ex.map(one, todo))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"{P19.short(m)} {pn}: done, {len(rows)} replies in file -> {path}", flush=True)


def _prep():
    """Point phase 19's loader at this phase's files: Kimi's replies, plus phase 22's g12 margins as Yes / No
    replies when they cover these items."""
    import phase19 as P19
    import phase22 as P22
    src = os.path.join("runs", "gemma3-4b-phase19")
    shutil.copy(os.path.join(src, "frontier.txt"), OUT)
    models = [open(os.path.join(src, "frontier.txt")).read().strip()]
    need = set()
    for t, (scores, *_r) in sets().items():
        if os.path.exists(scores):
            s = pd.read_csv(scores)
            need |= set(zip(s.loc[s["fired"], "top1_question"], s.loc[s["fired"], "question"]))
    ok = True
    for pn in P19.PROMPTS:
        mp = os.path.join(P22.OUT, f"margins_{pn}.csv")
        if not os.path.exists(mp):
            ok = False
            continue
        m = pd.read_csv(mp, keep_default_na=False)
        m = m[[k in need for k in zip(m["stored_question"], m["question"])]]
        ok &= len(m) >= len(need)
        m[["stored_question", "stored_answer", "question", "reply", "sec"]].to_csv(os.path.join(OUT, f"replies_g12_{pn}.csv"), index=False)
    if ok and need:
        models.insert(0, P22.G12)
    open(os.path.join(OUT, "models.txt"), "w").write("\n".join(models) + "\n")
    P19.OUT = OUT
    return [f"{P19.short(m)}-{pn}+num" for m in models if P19.short(m) == "g12" for pn in P19.PROMPTS]


def _labels(t, scores):
    import phase20 as P20
    _prep()
    return P20.labels(t, scores)


def step(tag):
    _env(tag)
    import evaluate
    t = f"nd4_{tag}"
    scores, q_p, *_r = sets()[t]
    out = os.path.join(OUT, f"{t}_step.csv")
    if os.path.exists(out):
        return
    s = _labels(t, scores)
    if s.loc[s["fired"], "missing"].any():
        raise SystemExit(f"{t}: some fired items have no Kimi reply yet; run phase21.py kimi again")
    q = pd.read_csv(q_p)
    sub = q[q["question"].isin(set(s.loc[s["label"] == "step", "question"]))].drop_duplicates("question")
    path = os.path.join(OUT, f"{t}_step_questions.csv")
    sub.to_csv(path, index=False)
    print(f"\n##### {t}: {len(sub)} step items #####", flush=True)
    if len(sub):
        evaluate.evaluate(reset=True, questions_path=path, out=out, memory_mode="corrections", gate=GATE, style="step")
    else:
        pd.DataFrame(columns=["question", "answer", "correct", "retrieved_correction_ids"]).to_csv(out, index=False)


def analyze():
    import phase19 as P19
    from grader import grade
    g12 = _prep()
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    arms = ["gate", "self", "self+num"] + g12 + ["kimi-self+num", "kimi-step+num", "three-way"]
    tot = {c: dict(n=0, fired=0, kept=0, copy=0, broke=0, right=0, base_right=0) for c in arms}
    unp = 0
    out("# Phase 21 — every fit check on a larger fresh near-duplicate set (generated by phase21.py analyze)\n")
    out("| store | items | fired | own source top-1 (of fired) |")
    out("|---|---|---|---|")
    per = []
    for t, (scores, q_p, off_p, gated_p) in sets().items():
        step_p = os.path.join(OUT, f"{t}_step.csv")
        if not all(os.path.exists(p) for p in (scores, off_p, gated_p, step_p)):
            out(f"| {t} | not complete | | |")
            continue
        s = _labels(t, scores).set_index("question")
        q = pd.read_csv(q_p).drop_duplicates("question")
        qs = q["question"]
        sq = s.loc[qs].reset_index()
        off = pd.read_csv(off_p, keep_default_na=False).drop_duplicates("question").set_index("question")
        gat = pd.read_csv(gated_p, keep_default_na=False).drop_duplicates("question").set_index("question")
        stp = pd.read_csv(step_p, keep_default_na=False).drop_duplicates("question").set_index("question")
        unp += int(sum(sq.loc[sq["fired"], c].isna().sum() for c in ("kimi-self", "kimi-step")))
        out(f"| {t} | {len(q)} | {int(sq['fired'].sum())} | {int((sq['fired'] & sq['own']).sum())} |")
        base = off.loc[qs, "correct"].astype(int).values
        g_right = gat.loc[qs, "correct"].astype(int).values
        a_off, a_gat = off.loc[qs, "answer"].astype(str).values, gat.loc[qs, "answer"].astype(str).values
        s_right = np.array([int(stp.loc[x, "correct"]) if x in stp.index else -1 for x in qs])
        a_stp = np.array([str(stp.loc[x, "answer"]) if x in stp.index else "" for x in qs])
        lab = sq["label"].values
        al = q["source_aliases"].values
        for c in arms:
            if c == "three-way":
                use = lab != "unrelated"
                right = np.where(lab == "same", g_right, np.where(lab == "step", s_right, base))
                ans = np.where(lab == "same", a_gat, np.where(lab == "step", a_stp, a_off))
            else:
                use = P19.decide(sq, c)
                right, ans = np.where(use, g_right, base), np.where(use, a_gat, a_off)
            cp = int(sum(grade(x, y, a)[0] for x, y, a in zip(qs, ans, al)))
            d = tot[c]
            d["n"] += len(q); d["fired"] += int(sq["fired"].sum()); d["kept"] += int(use.sum()); d["copy"] += cp
            d["broke"] += int(((right == 0) & (base == 1)).sum()); d["right"] += int(right.sum()); d["base_right"] += int(base.sum())
            if c in ("self+num", "kimi-step+num", "three-way", "kimi-self+num"):
                per += [(t, c, x) for x in qs[use]]
    out("")
    out(f"Unparseable Kimi replies (counted as No): {unp}\n")
    out("| arm | near-dups kept (of fired) | kept % | copies | broke (right with memory off) | accuracy |")
    out("|---|---|---|---|---|---|")
    for c in arms:
        d = tot[c]
        if not d["n"]:
            continue
        out(f"| {c} | {d['kept']} / {d['fired']} | {d['kept'] / max(d['fired'], 1):.1%} | {d['copy']} | "
            f"{d['broke']} / {d['base_right']} | {d['right'] / d['n']:.1%} |")
    out("")
    T = tot
    if T["gate"]["n"]:
        f = max(T["gate"]["fired"], 1)
        r = {c: T[c]["kept"] / f for c in arms}
        out("## Predictions\n")
        out(f"**P1 (self+num keeps <= 10% of fired near-dups):** {r['self+num']:.1%} -> {'holds' if r['self+num'] <= 0.10 else 'fails'}")
        out(f"**P2 (kimi-self+num keeps <= 3%, and fewer than self+num):** {r['kimi-self+num']:.1%} -> "
            f"{'holds' if r['kimi-self+num'] <= 0.03 and r['kimi-self+num'] < r['self+num'] else 'fails'}")
        out(f"**P3 (kimi-step+num keeps more than kimi-self+num, within 4 points of self+num):** {r['kimi-step+num']:.1%} -> "
            f"{'holds' if r['kimi-step+num'] > r['kimi-self+num'] and abs(r['kimi-step+num'] - r['self+num']) <= 0.04 else 'fails'}")
        out(f"**P4 (three-way copies <= kimi-step+num copies - 2):** {T['three-way']['copy']} vs {T['kimi-step+num']['copy']} -> "
            f"{'holds' if T['three-way']['copy'] <= T['kimi-step+num']['copy'] - 2 else 'fails'}")
        out("")
    out("## Kept items\n")
    for t, c, x in per:
        out(f"- {t} {c}: {x[:110]}")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"gpu": lambda: gpu(sys.argv[2]), "kimi": kimi, "step": lambda: step(sys.argv[2]), "analyze": analyze}[sys.argv[1]]()
