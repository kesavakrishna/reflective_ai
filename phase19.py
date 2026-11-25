"""Phase 19: a larger model as the fit checker (Gemma 3 4B still answers). See RESULTS.md ("Phase 19 design").

  python phase19.py pilot     # 20 dev items: pick the frontier checker by errors and latency -> frontier.txt
  python phase19.py score     # API: every fired item x {g12, frontier} x {self, step} -> replies_*.csv
  python phase19.py analyze   # -> runs/gemma3-4b-phase19/analysis.md

No answer generation; end-to-end answers are composed from the off and gated runs, as in phases 14-18.
"""

import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import phase14 as P14

OUT = os.path.join("runs", "gemma3-4b-phase19")
G12 = "google/gemma-3-12b-it"
FRONTIER_CANDIDATES = ("z-ai/glm-5.3-flash", "moonshotai/kimi-k3.1-pro")
PROMPTS = ("self", "step")
WORKERS = int(os.getenv("P19_WORKERS", "4"))


def short(model):
    return {"google/gemma-3-12b-it": "g12"}.get(model, model.split("/")[1].split("-")[0])


def frontier():
    return open(os.path.join(OUT, "frontier.txt")).read().strip()


def models():
    """Checkers that passed the pilot: g12 if it answered without errors, then the frontier pick."""
    return [m.strip() for m in open(os.path.join(OUT, "models.txt")) if m.strip()]


def parse_yes(reply):
    """First yes/no after removing any reasoning block; None if neither appears."""
    text = re.sub(r"<think>.*?</think>", " ", reply or "", flags=re.S | re.I)
    m = re.search(r"\b(yes|no)\b", text, flags=re.I)
    return None if m is None else m.group(1).lower() == "yes"


def ask(model, prompt_name, stored_q, stored_a, q):
    from fit_check import SELF_PROMPT, STEP_PROMPT
    from llm_client import generate
    pr = {"self": SELF_PROMPT, "step": STEP_PROMPT}[prompt_name]
    t = time.time()
    reply = generate(pr.format(stored_q=stored_q, stored_a=stored_a, q=q), model=model)
    return reply, time.time() - t


def fired_items(grp=None):
    """Distinct (stored_q, stored_a, q) over every fired item; grp "test" = phase 11 sets, "dev" = the rest."""
    rows = {}
    for tag, (scores, *_r) in P14.sets().items():
        if not os.path.exists(scores) or (grp and ("test" if tag.startswith("p11_") else "dev") != grp):
            continue
        s = pd.read_csv(scores)
        for r in s[s["fired"]].itertuples():
            rows[(r.top1_question, r.top1_answer, r.question)] = None
    return list(rows)


def pilot():
    os.makedirs(OUT, exist_ok=True)
    items = []
    for n in ("paraphrase", "twohop", "neardup", "train"):
        s = pd.read_csv(os.path.join(P14.P13, f"scores_{n}.csv")).query("fired & own").head(5)
        items += [(r.top1_question, r.top1_answer, r.question, n) for r in s.itertuples()]
    rows = []
    for m in (G12,) + FRONTIER_CANDIDATES:
        for sq, sa, q, n in items:
            try:
                reply, dt = ask(m, "self", sq, sa, q)
                err = ""
            except Exception as e:  # noqa: BLE001 - the pilot records any failure
                reply, dt, err = "", np.nan, f"{type(e).__name__}: {str(e)[:120]}"
            rows.append({"model": m, "type": n, "question": q, "reply": reply, "yes": parse_yes(reply), "sec": dt, "error": err})
            print(f"{short(m):6} {n:10} {dt:6.1f}s {parse_yes(reply)!s:5} {reply.strip()[:50]!r} {err}", flush=True)
            if err:  # the rule needs 0 errors, so one error already rules the model out
                break
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "pilot.csv"), index=False)
    pick = None
    for m in FRONTIER_CANDIDATES:
        x = d[d["model"] == m]
        med, errs = x["sec"].median(), int((x["error"] != "").sum())
        print(f"{m}: errors {errs}, median {med:.1f}s, unparseable {int(x['yes'].isna().sum())}")
        if pick is None and errs == 0 and med <= 10:
            pick = m
    if pick is None:
        raise SystemExit("no frontier candidate met the rule (0 errors, median <= 10 s)")
    open(os.path.join(OUT, "frontier.txt"), "w").write(pick + "\n")
    g12_ok = int((d.loc[d["model"] == G12, "error"] != "").sum()) == 0
    open(os.path.join(OUT, "models.txt"), "w").write(("" if not g12_ok else G12 + "\n") + pick + "\n")
    print(f"frontier checker: {pick}; g12 {'available' if g12_ok else 'NOT available (errors), its arms are skipped'}")


def score(grp):
    os.makedirs(OUT, exist_ok=True)
    items = fired_items(grp)
    lock = threading.Lock()
    for m in models():
        for pn in PROMPTS:
            path = os.path.join(OUT, f"replies_{short(m)}_{pn}.csv")
            done = pd.read_csv(path, keep_default_na=False) if os.path.exists(path) else pd.DataFrame(
                columns=["stored_question", "stored_answer", "question", "reply", "sec"])
            have = set(zip(done["stored_question"], done["question"]))
            todo = [it for it in items if (it[0], it[2]) not in have]
            rows = done.to_dict("records")
            print(f"{short(m)} {pn}: {len(todo)} to ask ({len(have)} done)", flush=True)
            t0 = time.time()

            def one(it):
                try:
                    reply, dt = ask(m, pn, *it)
                except Exception as e:  # noqa: BLE001 - skipped; a re-run of score asks it again
                    print(f"  failed ({type(e).__name__}), will retry on re-run: {it[2][:60]}", flush=True)
                    return
                with lock:
                    rows.append({"stored_question": it[0], "stored_answer": it[1], "question": it[2], "reply": reply, "sec": dt})
                    if len(rows) % 50 == 0:
                        pd.DataFrame(rows).to_csv(path, index=False)
                        print(f"  {short(m)} {pn}: {len(rows)} / {len(items)}  {time.time() - t0:.0f}s", flush=True)

            with ThreadPoolExecutor(WORKERS) as ex:
                list(ex.map(one, todo))
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{short(m)} {pn} {grp}: done, {len(rows)} replies in file -> {path}", flush=True)


def arms():
    return [f"{short(m)}-{pn}+num" for m in models() for pn in PROMPTS]


def load(tag, scores):
    from number_check import numbers_conflict
    s = pd.read_csv(scores).drop_duplicates("question")
    s["num_conflict"] = [numbers_conflict(a, b) for a, b in zip(s["top1_question"], s["question"])]
    for m in models():
        for pn in PROMPTS:
            r = pd.read_csv(os.path.join(OUT, f"replies_{short(m)}_{pn}.csv"), keep_default_na=False)
            yes = {(a, q): parse_yes(x) for a, q, x in zip(r["stored_question"], r["question"], r["reply"])}
            s[f"{short(m)}-{pn}"] = [yes.get((a, q), "missing") for a, q in zip(s["top1_question"], s["question"])]
    return s


def decide(s, c):
    fired = s["fired"].values.astype(bool)
    if c == "gate":
        return fired
    ok = ~s["num_conflict"].values.astype(bool) if c.endswith("+num") else np.ones(len(s), bool)
    if c.startswith("self"):
        return fired & ok & (s["self_margin"] > 0).values
    col = c.removesuffix("+num")
    return fired & ok & (s[col] == True).values  # noqa: E712 - None (unparseable) counts as No


def analyze():
    from grader import grade
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    S = P14.sets()
    sc = {t: load(t, S[t][0]) for t in S if os.path.exists(S[t][0])}
    checkers = ["self", "self+num"] + arms()
    out("# Phase 19 — a larger model as the fit checker (generated by phase19.py analyze)\n")
    out(f"Frontier checker (pilot rule): {frontier()}\n")

    def own(t):
        s = sc[t]
        return s[s["fired"] & s["own"]]

    res = {}
    for t, (scores, qfile, off_p, gated_p) in S.items():
        if t not in sc or off_p is None or not os.path.exists(gated_p):
            continue
        q = pd.read_csv(qfile)
        off = pd.read_csv(off_p, keep_default_na=False).drop_duplicates("question").set_index("question")
        gat = pd.read_csv(gated_p, keep_default_na=False).drop_duplicates("question").set_index("question")
        s = sc[t].set_index("question").loc[q["question"]].reset_index()
        base = off.loc[q["question"], "correct"].astype(int).values
        g_right = gat.loc[q["question"], "correct"].astype(int).values
        g_fix = (g_right == 1) & (base == 0)
        for c in ["gate"] + checkers:
            use = decide(s, c)
            right = np.where(use, g_right, base)
            copy = None
            if "source_aliases" in q:
                ans = np.where(use, gat.loc[q["question"], "answer"].astype(str).values, off.loc[q["question"], "answer"].astype(str).values)
                copy = int(sum(grade(x, a, al)[0] for x, a, al in zip(q["question"], ans, q["source_aliases"])))
            f = s["fired"].values.astype(bool)
            res[(c, t)] = {"acc": right.mean(), "broke": int(((right == 0) & (base == 1)).sum()),
                           "fix_kept": int((g_fix & use).sum()), "g_fix": int(g_fix.sum()), "copy": copy,
                           "fired_kept": use[f].mean() if f.any() else np.nan}

    out("## Unparseable replies (counted as No)\n")
    for a in arms():
        col = a.removesuffix("+num")
        n = sum(int(sc[t].loc[sc[t]["fired"], col].isna().sum()) for t in sc)  # None = unparseable; "missing" is not NaN
        out(f"- {col}: {n}")
    out("")

    cols = [a.removesuffix("+num") for a in arms()]
    covered = {t: not any((sc[t].loc[sc[t]["fired"], c] == "missing").any() for c in cols) for t in sc}
    out("## Coverage (every fired item has a reply from every arm)\n")
    out("- " + "; ".join(f"{t}: {'yes' if v else 'no'}" for t, v in covered.items()) + "\n")
    dev_ok = all(covered[t] for t in sc if not t.startswith("p11_"))
    test_ok = all(covered[t] for t in sc if t.startswith("p11_"))
    if dev_ok:
        out("## Dev (phase 11 dev sets + phase 13 sets; reported, no tuning)\n")
        out("| checker | keeps dev paraphrases | blocks dev near-dups | p13: keeps paraphrases | keeps train | blocks near-dups | two-hop fired kept | two-hop fixes kept | near-dup copies |")
        out("|---|---|---|---|---|---|---|---|---|")
        for c in checkers:
            cells = [f"{decide(own('dev_para'), c).mean():.1%}", f"{(~decide(own('dev_neardup2'), c)).mean():.1%}",
                     f"{decide(own('p13_paraphrase'), c).mean():.1%}", f"{decide(own('p13_train'), c).mean():.1%}",
                     f"{(~decide(own('p13_neardup'), c)).mean():.1%}", f"{res[(c, 'p13_twohop')]['fired_kept']:.1%}",
                     f"{res[(c, 'p13_twohop')]['fix_kept']} / {res[(c, 'p13_twohop')]['g_fix']}", str(res[(c, 'p13_neardup')]['copy'])]
            out(f"| {c} | " + " | ".join(cells) + " |")
        out("")

    nd = ["p11_neardup", "p11_neardup2"]
    nd_all = pd.concat([own(t) for t in nd]).drop_duplicates("question")
    if test_ok:
        out("## Test (phase 11 sets)\n")
        out("| checker | keeps paraphrases | keeps train | near-dups kept (of distinct) | two-hop fired kept | two-hop fixes kept | paraphrase acc. | two-hop acc. | train acc. | near-dup copies | near-dup broke |")
        out("|---|---|---|---|---|---|---|---|---|---|---|")
        for c in ["gate"] + checkers:
            r = lambda t, k: res[(c, t)][k]
            out(f"| {c} | {decide(own('p11_paraphrase'), c).mean():.1%} | {decide(own('p11_train'), c).mean():.1%} | "
                f"{int(decide(nd_all, c).sum())} / {len(nd_all)} | {r('p11_twohop', 'fired_kept'):.1%} | "
                f"{r('p11_twohop', 'fix_kept')} / {r('p11_twohop', 'g_fix')} | {r('p11_paraphrase', 'acc'):.1%} | "
                f"{r('p11_twohop', 'acc'):.1%} | {r('p11_train', 'acc'):.1%} | {sum(r(t, 'copy') for t in nd)} | "
                f"{sum(r(t, 'broke') for t in nd)} |")
        out("")
        for c in arms():
            for x in nd_all[decide(nd_all, c)].itertuples():
                out(f"- {c} keeps: {x.question[:100]}  || stored: {x.top1_question[:80]}")
        out("")

        out("## Predictions\n")
        F = short(frontier())
        k = lambda c: int(decide(nd_all, c).sum())
        kp = lambda c: decide(own("p11_paraphrase"), c).mean()
        c = "g12-self+num"
        if c in arms():
            out(f"**P1 (g12-self+num: <= 4 near-dups, >= 95% paraphrases):** {k(c)}, {kp(c):.1%} -> "
                f"{'holds' if k(c) <= 4 and kp(c) >= 0.95 else 'fails'}")
        else:
            out("**P1:** not run: Gemma 3 12B was not available on the API (pilot errors)")
        c = f"{F}-self+num"
        fk = res[(c, "p11_twohop")]["fired_kept"]
        out(f"**P2 ({c}: keeps <= 40% of fired two-hop):** {fk:.1%} -> {'holds' if fk <= 0.40 else 'fails'}")
        c = f"{F}-step+num"
        fx = res[(c, "p11_twohop")]["fix_kept"]
        out(f"**P3 ({c}: >= 95% paraphrases, >= 21 two-hop fixes, <= 4 near-dups):** {kp(c):.1%}, {fx} / "
            f"{res[(c, 'p11_twohop')]['g_fix']}, {k(c)} -> {'holds' if kp(c) >= 0.95 and fx >= 21 and k(c) <= 4 else 'fails'}")
        ps, ts = res[("self+num", "p11_paraphrase")]["acc"], res[("self+num", "p11_twohop")]["acc"]
        for c in (f"{F}-self+num", f"{F}-step+num"):
            cp = sum(res[(c, t)]["copy"] for t in nd)
            pa, ta = res[(c, "p11_paraphrase")]["acc"], res[(c, "p11_twohop")]["acc"]
            out(f"**P4 candidate {c} (copies <= 5; paraphrase within 1 point of {ps:.1%}; two-hop >= {ts:.1%}):** copies {cp}, "
                f"paraphrase {pa:.1%}, two-hop {ta:.1%} -> {'holds' if cp <= 5 and ps - pa <= 0.01 and ta >= ts else 'fails'}")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"pilot": pilot, "score": lambda: score(sys.argv[2]), "analyze": analyze}[sys.argv[1]]()
