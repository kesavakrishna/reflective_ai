"""Phase 25: the Kimi + 12B system on fresh paraphrases and two-hop questions. See RESULTS.md ("Phase 25 design").

The sets are build_fresh25.py's questions_{para,twohop}25_{p3,p4,p13}.csv, one per correction store. Nothing is tuned.

  python phase25.py gpu p4      # Gemma 4B: off / gated runs, direct questions off, top-1 + self-check scores (one store)
  python phase25.py kimi        # Kimi K3.1 Pro, phase 19's two prompts, on every fired item (resumable)
  python phase22.py score       # the 12B margins on the same items (phase22.items() includes these sets)
  python phase25.py step p4     # Gemma 4B: step-header answers for the items labelled "step"
  python phase25.py g12         # Gemma 12B: step-header and no-memory answers for the step items (resumable)
  python phase25.py analyze     # -> runs/gemma3-4b-phase25/analysis.md
P25_PILOT=2 runs everything on the builder's pilot files, into runs/gemma3-4b-phase25_pilot/.
"""

import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

PILOT = int(os.getenv("P25_PILOT", "0"))
OUT = os.path.join("runs", "gemma3-4b-phase25" + ("_pilot" if PILOT else ""))
GATE = 0.7
STORES = {"p3": os.path.join("runs", "gemma3-4b-twotrack"), "p4": os.path.join("runs", "gemma3-4b-phase4"),
          "p13": os.path.join("runs", "gemma3-4b-phase13")}
KINDS = ("para", "twohop")
WORKERS = int(os.getenv("P19_WORKERS", "6"))


def qfile(kind, tag, suffix=""):  # build_fresh25.out_path, without importing the API builder
    return f"data/questions_{kind}25_{tag}{suffix}{'_pilot' if PILOT else ''}.csv"


def sets():
    """set -> (scores CSV, questions CSV, off run, gated run), in phase14.sets()'s layout."""
    return {f"{k}25_{t}": (os.path.join(OUT, f"scores_{k}_{t}.csv"), qfile(k, t), os.path.join(OUT, f"{k}_{t}_off.csv"),
                           os.path.join(OUT, f"{k}_{t}_gated.csv")) for k in KINDS for t in STORES}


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
    d_off = os.path.join(OUT, f"direct_{tag}_off.csv")
    if not os.path.exists(d_off):
        print(f"\n##### {tag} / direct / off #####", flush=True)
        evaluate.evaluate(reset=True, questions_path=qfile("twohop", tag, "_direct"), out=d_off, use_memory=False)
    for k in KINDS:
        scores, q_p, off_p, gated_p = sets()[f"{k}25_{tag}"]
        for arm, p, kw in (("off", off_p, {"use_memory": False}), ("gated", gated_p, {"memory_mode": "corrections", "gate": GATE})):
            if not os.path.exists(p):
                print(f"\n##### {k} {tag} / {arm} #####", flush=True)
                evaluate.evaluate(reset=True, questions_path=q_p, out=p, **kw)
        if os.path.exists(scores):
            continue
        model, tok = load_local()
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
        print(f"{k} {tag}: {len(rows)} scored, gate fired on {fired.sum()} -> {scores}", flush=True)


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
    """Point phase 19's loader at this phase's files: Kimi's replies, plus phase 22's g12 margins when they cover
    every fired item."""
    import phase19 as P19
    import phase22 as P22
    os.makedirs(OUT, exist_ok=True)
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
        m = m[[k in need for k in zip(m["stored_question"], m["question"])]].drop_duplicates(["stored_question", "question"])
        ok &= len(m) >= len(need)
        m[["stored_question", "stored_answer", "question", "reply", "sec"]].to_csv(os.path.join(OUT, f"replies_g12_{pn}.csv"), index=False)
    if ok and need:
        models.insert(0, P22.G12)
    open(os.path.join(OUT, "models.txt"), "w").write("\n".join(models) + "\n")
    P19.OUT = OUT
    return [f"g12-{pn}+num" for pn in P19.PROMPTS] if models[0] == P22.G12 else []


def _labels(t, scores):
    import phase20 as P20
    _prep()
    return P20.labels(t, scores)


def step(tag):
    _env(tag)
    import evaluate
    for k in KINDS:
        t = f"{k}25_{tag}"
        scores, q_p, *_r = sets()[t]
        out = os.path.join(OUT, f"{t}_step.csv")
        if os.path.exists(out):
            continue
        s = _labels(t, scores)
        if s.loc[s["fired"], "missing"].any():
            raise SystemExit(f"{t}: some fired items have no Kimi reply yet; run phase25.py kimi again")
        q = pd.read_csv(q_p)
        sub = q[q["question"].isin(set(s.loc[s["label"] == "step", "question"]))].drop_duplicates("question")
        path = os.path.join(OUT, f"{t}_step_questions.csv")
        sub.to_csv(path, index=False)
        print(f"\n##### {t}: {len(sub)} step items #####", flush=True)
        if len(sub):
            evaluate.evaluate(reset=True, questions_path=path, out=out, memory_mode="corrections", gate=GATE, style="step")
        else:
            pd.DataFrame(columns=["question", "answer", "correct", "expected_answer", "retrieved_correction_ids"]).to_csv(out, index=False)


def g12():
    """The 12B on the step items: with the 4B's step-header block (the same retrieved corrections), and with no memory."""
    os.environ.update({"HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})
    import phase22
    import phase24 as P24
    from agent import build_prompt
    from grader import grade
    model, tok = None, None
    for arm in ("step", "off"):
        for t in sets():
            p = os.path.join(OUT, f"{t}_step.csv")
            if not os.path.exists(p):
                raise SystemExit(f"{t}: no step answers yet; run phase25.py step first")
            path = os.path.join(OUT, f"g12{arm}_{t}.csv")
            src = pd.read_csv(p, keep_default_na=False)
            done = pd.read_csv(path, keep_default_na=False) if os.path.exists(path) else pd.DataFrame()
            have = set(done["question"]) if len(done) else set()
            todo = [r for r in src.itertuples() if r.question not in have]
            if not todo:
                if not os.path.exists(path):
                    pd.DataFrame(columns=["question", "answer", "correct", "expected_answer"]).to_csv(path, index=False)
                continue
            if model is None:
                model, tok = phase22.load()
            C = P24.corrections(STORES[t.split("_")[1]])
            rows, t0 = done.to_dict("records"), time.time()
            for i, r in enumerate(todo):
                corr = P24._corr_dicts(C, P24.ids(r.retrieved_correction_ids)) if arm == "step" else None
                a = P24.gen12(model, tok, build_prompt(r.question, [], corr, style="step" if arm == "step" else None))
                rows.append({"question": r.question, "answer": a, "correct": int(grade(r.question, a, r.expected_answer)[0]),
                             "expected_answer": r.expected_answer})
                if (i + 1) % 20 == 0:
                    pd.DataFrame(rows).to_csv(path, index=False)
                    print(f"  g12{arm} {t}: {i + 1} / {len(todo)}  {time.time() - t0:.0f}s", flush=True)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"g12{arm} {t}: {len(rows)} answers, {sum(int(x['correct']) for x in rows)} right -> {path}", flush=True)


THREE = {"three-way (4B step)": None, "system: three-way (12B step)": "g12step", "three-way (12B-off step)": "g12off"}


def analyze():
    import phase19 as P19
    from grader import grade
    g12_arms = _prep()
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    arms = ["off", "gate", "self+num"] + g12_arms + ["kimi-self+num", "kimi-step+num"] + list(THREE)
    out("# Phase 25 — the Kimi + 12B system on fresh paraphrases and two-hop questions (generated by phase25.py analyze)\n")
    out("| set | items | fired | own source top-1 (of fired) | labelled step |")
    out("|---|---|---|---|---|")
    tot = {(k, c): dict(n=0, fired=0, kept=0, right=0, fix=0, broke=0, base_right=0, copy=0, solv=0, solv_right=0)
           for k in KINDS for c in arms}
    unp = 0
    for t, (scores, q_p, off_p, gated_p) in sets().items():
        k, tag = t.split("25_")
        s = _labels(t, scores).set_index("question")
        q = pd.read_csv(q_p).drop_duplicates("question")
        qs = q["question"]
        sq = s.loc[qs].reset_index()
        unp += int(sum(sq.loc[sq["fired"], c].isna().sum() for c in ("kimi-self", "kimi-step")))
        rd = lambda p: pd.read_csv(p, keep_default_na=False).drop_duplicates("question").set_index("question")  # noqa: E731
        off, gat = rd(off_p), rd(gated_p)
        base, g_right = off.loc[qs, "correct"].astype(int).values, gat.loc[qs, "correct"].astype(int).values
        a_off, a_gat = off.loc[qs, "answer"].astype(str).values, gat.loc[qs, "answer"].astype(str).values
        lab = sq["label"].values
        out(f"| {t} | {len(q)} | {int(sq['fired'].sum())} | {int((sq['fired'] & sq['own']).sum())} | {int((lab == 'step').sum())} |")
        if k == "twohop":
            dq = pd.read_csv(qfile("twohop", tag, "_direct")).drop_duplicates("two_hop").set_index("two_hop")
            doff = rd(os.path.join(OUT, f"direct_{tag}_off.csv"))
            solv = np.array([int(doff.loc[dq.loc[x, "question"], "correct"]) for x in qs])
        else:
            solv = np.ones(len(qs), int)
        for c in arms:
            if c == "off":
                right, ans, use = base, a_off, np.zeros(len(qs), bool)
            elif c in THREE:
                pre = THREE[c]
                p = os.path.join(OUT, f"{t}_step.csv") if pre is None else os.path.join(OUT, f"{pre}_{t}.csv")
                st = rd(p)
                s_right = np.array([int(st.loc[x, "correct"]) if x in st.index else -1 for x in qs])
                a_stp = np.array([str(st.loc[x, "answer"]) if x in st.index else "" for x in qs])
                if ((lab == "step") & (s_right < 0)).any():
                    raise SystemExit(f"{t}: {c} answers missing for step items")
                use = lab != "unrelated"
                right = np.where(lab == "same", g_right, np.where(lab == "step", s_right, base))
                ans = np.where(lab == "same", a_gat, np.where(lab == "step", a_stp, a_off))
            else:
                use = P19.decide(sq, c)
                right, ans = np.where(use, g_right, base), np.where(use, a_gat, a_off)
            d = tot[(k, c)]
            d["n"] += len(qs); d["fired"] += int(sq["fired"].sum()); d["kept"] += int((use & sq["fired"].values).sum())
            d["right"] += int(right.sum()); d["base_right"] += int(base.sum())
            d["fix"] += int(((right == 1) & (base == 0)).sum()); d["broke"] += int(((right == 0) & (base == 1)).sum())
            d["solv"] += int(solv.sum()); d["solv_right"] += int((right * solv).sum())
            if k == "twohop":
                d["copy"] += int(sum(grade(x, y, a)[0] for x, y, a in zip(qs, ans, q["bridge_aliases"])))
    out("")
    out(f"Unparseable Kimi replies (counted as No): {unp}\n")
    pc = lambda a, b: a / max(b, 1)  # noqa: E731
    out("## Paraphrases\n")
    out("| arm | fired kept | accuracy | fixes | broke |")
    out("|---|---|---|---|---|")
    for c in arms:
        d = tot[("para", c)]
        out(f"| {c} | {d['kept']} / {d['fired']} ({pc(d['kept'], d['fired']):.1%}) | {pc(d['right'], d['n']):.1%} | {d['fix']} | {d['broke']} |")
    out("")
    out("## Two-hop\n")
    out("| arm | fired kept | accuracy | accuracy, solvable | fixes | broke (of right with memory off) | copies of the bridge answer |")
    out("|---|---|---|---|---|---|---|")
    for c in arms:
        d = tot[("twohop", c)]
        out(f"| {c} | {d['kept']} / {d['fired']} ({pc(d['kept'], d['fired']):.1%}) | {pc(d['right'], d['n']):.1%} | "
            f"{pc(d['solv_right'], d['solv']):.1%} ({d['solv']}) | {d['fix']} | {d['broke']} / {d['base_right']} | {d['copy']} |")
    out("")
    S, G = "system: three-way (12B step)", "gate"
    acc = lambda k, c: pc(tot[(k, c)]["right"], tot[(k, c)]["n"])  # noqa: E731
    out("## Predictions\n")
    out(f"**P1 (system paraphrase accuracy within 1 point of the gate's):** {acc('para', S):.1%} vs {acc('para', G):.1%} -> "
        f"{'holds' if abs(acc('para', S) - acc('para', G)) <= 0.01 + 1e-9 else 'fails'}")
    out(f"**P2 (system two-hop accuracy >= self+num + 12 points):** {acc('twohop', S):.1%} vs {acc('twohop', 'self+num'):.1%} -> "
        f"{'holds' if acc('twohop', S) >= acc('twohop', 'self+num') + 0.12 - 1e-9 else 'fails'}")
    c0 = "three-way (12B-off step)"
    out(f"**P3 (system two-hop accuracy >= three-way with 12B-off + 15 points):** {acc('twohop', S):.1%} vs {acc('twohop', c0):.1%} -> "
        f"{'holds' if acc('twohop', S) >= acc('twohop', c0) + 0.15 - 1e-9 else 'fails'}")
    d = tot[("twohop", S)]
    out(f"**P4 (system breaks <= 5% of two-hop answers right with memory off):** {d['broke']} / {d['base_right']} "
        f"({pc(d['broke'], d['base_right']):.1%}) -> {'holds' if d['broke'] <= 0.05 * d['base_right'] else 'fails'}")
    kp, kt = tot[("para", "kimi-step+num")], tot[("twohop", "kimi-step+num")]
    out(f"**P5 (kimi-step+num keeps >= 97% of fired paraphrases and >= 85% of fired two-hop):** "
        f"{pc(kp['kept'], kp['fired']):.1%} / {pc(kt['kept'], kt['fired']):.1%} -> "
        f"{'holds' if pc(kp['kept'], kp['fired']) >= 0.97 and pc(kt['kept'], kt['fired']) >= 0.85 else 'fails'}")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"gpu": lambda: gpu(sys.argv[2]), "kimi": kimi, "step": lambda: step(sys.argv[2]), "g12": g12,
     "analyze": analyze}[cmd]()
