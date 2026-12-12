"""Phase 38: retrieval at scale. Grow the correction store from phase 4's 119 records toward ~10,000 with TriviaQA
train questions the 4B gets wrong, and measure what the 0.7 gate does. See RESULTS.md ("Phase 38 design").

  python phase38.py run       # pool, embeddings, store walk per size, 4B answers + self-check -> runs/gemma3-4b-phase38/
  python phase38.py analyze   # -> runs/gemma3-4b-phase38/analysis.md
"""

import glob
import json
import os
import sys

os.environ.update({"LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join("runs", "gemma3-4b-phase38")
P4 = os.path.join("runs", "gemma3-4b-phase4")
GATE = 0.7
POOL = 20000
SIZES = (0, 1000, 3000, 10000, 20000)  # pool questions considered; only the 4B's failures among them are stored


def _read(p):
    return pd.read_csv(p, keep_default_na=False).drop_duplicates("question")


def pool():
    """20,000 TriviaQA train questions (seed 38) that no question set of this project uses, aliases joined by "|"."""
    p = os.path.join(OUT, "pool.csv")
    if os.path.exists(p):
        return _read(p)
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download("mandarjoshi/trivia_qa", "rc.nocontext/train-00000-of-00001.parquet", repo_type="dataset"),
                         columns=["question", "answer"])
    df["question"] = df["question"].str.strip()
    df = df.drop_duplicates("question")
    df["aliases"] = df["answer"].map(lambda a: [str(a["value"]).strip()] + sorted({str(x).strip() for x in a["aliases"]} - {str(a["value"]).strip()}))
    df = df[df["aliases"].map(lambda al: all("|" not in x for x in al) and min(map(len, al)) >= 3) & (df["question"].str.len() <= 200)]
    used = set()
    for f in glob.glob("data/questions_*.csv"):
        q = pd.read_csv(f)
        if "question" in q.columns:
            used |= set(q["question"].astype(str).str.strip())
    df = df[~df["question"].isin(used)].sample(n=POOL, random_state=38)
    out = pd.DataFrame({"question": df["question"].values, "correct_answer": df["aliases"].map(lambda a: a[0]).values,
                        "expected_answer": df["aliases"].map("|".join).values})
    out.to_csv(p, index=False)
    return out


def evalsets():
    """held-out (all 250, with the 4B's memory-off result), and the paraphrases / two-hop items whose source is stored."""
    store = _read(os.path.join(P4, "corrections.csv"))
    ho = _read(os.path.join(P4, "holdout_off.csv"))[["question", "expected_answer", "answer", "correct"]]
    ho = ho.rename(columns={"answer": "off_answer", "correct": "off_correct"}).assign(set="holdout", source_question="")
    pa = pd.read_csv("data/questions_trivia_v2_paraphrase.csv")
    th = pd.read_csv("data/questions_twohop.csv")
    sets = [ho]
    for name, d in (("paraphrase", pa), ("twohop", th)):
        d = d[d["source_question"].isin(store["question"])][["question", "expected_answer", "source_question"]]
        sets.append(d.assign(set=name, off_answer="", off_correct=-1))
    return store, pd.concat(sets, ignore_index=True).drop_duplicates(["set", "question"]).reset_index(drop=True)


def run():
    from agent import build_prompt
    from fit_check import self_margin
    from grader import grade
    from llm_client import _embed_model, generate, load_local
    from number_check import numbers_conflict
    os.makedirs(OUT, exist_ok=True)
    pl = pool()
    store, ev = evalsets()
    recs = pd.concat([store[["question", "wrong_answer", "correct_answer"]].assign(kind="store", expected_answer=""),
                      pl.assign(kind="pool", wrong_answer="")], ignore_index=True)  # record i < 119: phase 4 store
    ep = os.path.join(OUT, "emb.npz")  # *.npz is gitignored; rebuilt in a few minutes
    if not os.path.exists(ep):
        enc = lambda t: _embed_model.encode(list(t), batch_size=256, normalize_embeddings=True, show_progress_bar=False)  # noqa: E731
        np.savez(ep, R=enc(recs["question"]), E=enc(ev["question"]))
    z = np.load(ep)
    S = z["E"] @ z["R"].T
    n0 = len(store)
    # the 4B's memory-off answers to pool questions, asked lazily: a pool record exists only if the 4B gets it wrong
    pa_p = os.path.join(OUT, "pool_answers.json")
    pans = json.load(open(pa_p, encoding="utf-8")) if os.path.exists(pa_p) else {}

    def stored(j):
        if j < n0:
            return True
        k = str(j)
        if k not in pans:
            a = generate(build_prompt(recs.at[j, "question"], [], [])).strip()
            pans[k] = [a, bool(grade(recs.at[j, "question"], a, recs.at[j, "expected_answer"])[0])]
            if len(pans) % 25 == 0:
                json.dump(pans, open(pa_p, "w", encoding="utf-8"))
        return not pans[k][1]

    rows = []
    for size in SIZES:
        live = n0 + size
        for i in range(len(ev)):
            top = None
            for j in np.argsort(-S[i, :live]):
                if S[i, j] < GATE:
                    break
                if stored(j):
                    top = int(j)
                    break
            rows.append({"size": size, "i": i, "top": -1 if top is None else top, "cos": float(S[i, top]) if top is not None else float("nan")})
        print(f"size {size}: walked; {len(pans)} pool questions asked", flush=True)
    json.dump(pans, open(pa_p, "w", encoding="utf-8"))
    W = pd.DataFrame(rows)
    W.to_csv(os.path.join(OUT, "walk.csv"), index=False)
    # one 4B answer and one self-check per distinct (item, record) pair that fires
    gp = os.path.join(OUT, "answers.csv")
    done = {(r["i"], r["top"]): r for r in pd.read_csv(gp, keep_default_na=False).to_dict("records")} if os.path.exists(gp) else {}
    model, tok = load_local()
    for i, j in sorted({(int(r.i), int(r.top)) for r in W.itertuples() if r.top >= 0} - set(done)):
        q, rec = ev.at[i, "question"], recs.iloc[j]
        wrong = rec["wrong_answer"] if j < n0 else pans[str(j)][0]
        a = generate(build_prompt(q, [], [{"question": rec["question"], "wrong_answer": wrong, "correct_answer": rec["correct_answer"]}])).strip()
        done[(i, j)] = {"i": i, "top": j, "answer": a, "correct": int(grade(q, a, ev.at[i, "expected_answer"])[0]),
                        "self": self_margin(model, tok, rec["question"], rec["correct_answer"], q)[0],
                        "num_conflict": numbers_conflict(rec["question"], q), "own": rec["question"] == ev.at[i, "source_question"],
                        "rec_right": bool(grade(q, rec["correct_answer"], ev.at[i, "expected_answer"])[0])}
        if len(done) % 25 == 0:
            pd.DataFrame(done.values()).to_csv(gp, index=False)
    pd.DataFrame(done.values()).to_csv(gp, index=False)
    # memory-off answers for paraphrase / two-hop items (held-out has phase 4's)
    op = os.path.join(OUT, "off.csv")
    if not os.path.exists(op):
        off = []
        for i in ev.index[ev["set"] != "holdout"]:
            a = generate(build_prompt(ev.at[i, "question"], [], [])).strip()
            off.append({"i": i, "off_answer": a, "off_correct": int(grade(ev.at[i, "question"], a, ev.at[i, "expected_answer"])[0])})
        pd.DataFrame(off).to_csv(op, index=False)
    ev.to_csv(os.path.join(OUT, "eval.csv"), index=False)
    print("done", flush=True)


def analyze():
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    ev = pd.read_csv(os.path.join(OUT, "eval.csv"), keep_default_na=False)
    off = pd.read_csv(os.path.join(OUT, "off.csv")).set_index("i")
    for i in off.index:
        ev.at[i, "off_correct"] = off.at[i, "off_correct"]
    W = pd.read_csv(os.path.join(OUT, "walk.csv"))
    A = pd.read_csv(os.path.join(OUT, "answers.csv"), keep_default_na=False)
    A["self"] = A["self"].astype(float)
    A["num_conflict"] = A["num_conflict"].astype(str) == "True"
    A["own"] = A["own"].astype(str) == "True"
    A["rec_right"] = A["rec_right"].astype(str) == "True"
    pans = json.load(open(os.path.join(OUT, "pool_answers.json"), encoding="utf-8"))
    n0 = 119
    D = W.merge(ev[["set", "off_correct"]], left_on="i", right_index=True).merge(A, on=["i", "top"], how="left")
    D["fired"] = D["top"] >= 0
    D["own"] = D["own"].fillna(False).astype(bool)
    D["kept"] = D["fired"] & (D["self"] > 0) & ~D["num_conflict"].fillna(False).astype(bool)
    D["gated_ok"] = np.where(D["fired"], D["correct"], D["off_correct"])
    D["sys_ok"] = np.where(D["kept"], D["correct"], D["off_correct"])  # gate + 4B self-check + number rule
    asked = len(pans)
    wrong = sum(not v[1] for v in pans.values())
    out("# Phase 38 — retrieval at scale (generated by phase38.py analyze)\n")
    out(f"Pool questions the 4B was asked (only those some eval item retrieved above the gate): {asked}; it got {wrong} wrong "
        f"({wrong / max(asked, 1):.0%}), and only those are stored. Estimated store size = 119 + pool size x that rate.\n")
    out("| pool size | est. store | set | items | fired | own record top-1 | other record top-1 | gated acc | gate + self + num acc | memory-off acc |")
    out("|---|---|---|---|---|---|---|---|---|---|")
    rate = wrong / max(asked, 1)
    for size in sorted(D["size"].unique()):
        for s in ("holdout", "paraphrase", "twohop"):
            d = D[(D["size"] == size) & (D["set"] == s)]
            other = d["fired"] & ~d["own"]
            out(f"| {size} | {119 + size * rate:,.0f} | {s} | {len(d)} | {d['fired'].sum()} | {d['own'].sum()} | {other.sum()} | "
                f"{d['gated_ok'].mean():.1%} | {d['sys_ok'].mean():.1%} | {d['off_correct'].mean():.1%} |")
    big = D[D["size"] == D["size"].max()]
    h = big[big["set"] == "holdout"]
    hf = h[h["fired"]]
    knew = hf[hf["off_correct"] == 1]
    broke = int((knew["correct"] == 0).sum())
    leak = int(hf["rec_right"].sum())
    out(f"\nLargest store, held-out: {len(hf)} fire; {len(knew)} of them the 4B knew, of which the record breaks {broke}. "
        f"The fired record's answer is itself right for the held-out question (a TriviaQA near-duplicate) on {leak}.")
    blocked = int((hf["fired"] & ~hf["kept"]).sum())
    own = big[big["own"] & big["set"].isin(["paraphrase", "twohop"])]
    out(f"The self-check + number rule blocks {blocked} / {len(hf)} held-out firings, and keeps {int(own['kept'].sum())} / {len(own)} "
        f"own-record firings on paraphrases and two-hop.\n")
    out("## Predictions\n")
    f1 = h["fired"].mean()
    out(f"**P1 (largest store: >= 10% of held-out questions fire the gate; 0 at 119 records):** {f1:.1%} -> {'holds' if f1 >= 0.10 else 'fails'}")
    pa0 = D[(D["size"] == 0) & (D["set"] == "paraphrase")]["own"].mean()
    pa1 = big[big["set"] == "paraphrase"]["own"].mean()
    out(f"**P2 (paraphrases still retrieve their own record, a drop of <= 3 points):** {pa0:.1%} -> {pa1:.1%} -> "
        f"{'holds' if pa0 - pa1 <= 0.03 else 'fails'}")
    b3 = broke / len(knew) if len(knew) else float("nan")
    out(f"**P3 (of held-out items the 4B knew that fire, >= 20% are broken):** {broke} / {len(knew)} ({b3:.0%}) -> {'holds' if b3 >= 0.2 else 'fails'}")
    k4 = own["kept"].mean() if len(own) else float("nan")
    bl = blocked / len(hf) if len(hf) else float("nan")
    out(f"**P4 (the self-check + number rule blocks >= 80% of held-out firings and keeps >= 90% of own-record firings):** blocks {bl:.0%}, "
        f"keeps {k4:.0%} -> {'holds' if bl >= 0.8 and k4 >= 0.9 else 'fails'}")
    worst = 0
    for s in ("paraphrase", "twohop"):
        a0 = D[(D["size"] == 0) & (D["set"] == s)]["sys_ok"].mean()
        a1 = big[big["set"] == s]["sys_ok"].mean()
        worst = max(worst, a0 - a1)
        out(f"  {s}: gate + self + num {a0:.1%} at 119 records -> {a1:.1%} at the largest store")
    out(f"**P5 (with gate + self + num, paraphrase and two-hop accuracy fall <= 3 points):** worst drop {worst * 100:.1f} -> {'holds' if worst <= 0.03 else 'fails'}")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"run": run, "analyze": analyze}[sys.argv[1]]()
