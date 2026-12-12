"""Phase 11: a gate that checks whether a stored correction fits the question, not just its similarity.

The 0.7 MiniLM gate can't separate "the same question reworded" from "the same wording, a different
question" (phase 8, findings 27-28). Three checkers run on top of it, each deciding whether the
top-1 correction (the one that cleared 0.7) may be used:
  minilm  MiniLM cosine of the top-1 above a stricter threshold, tuned on dev (the baseline idea)
  ce      cross-encoder/quora-distilroberta-base, a duplicate-question classifier scored on
          (stored question, new question), threshold tuned on dev
  self    Gemma itself, asked whether the new question asks for the same thing so that the stored
          answer is also its answer; yes if logit("Yes") > logit("No"), no tuning
Dev (tuning) = phase 3 store: its paraphrases (should keep) and data/questions_neardup2_dev.csv (should
block). Test = phase 4 store: train / paraphrase / held-out, two-hop, phase 8's near-duplicates
and data/questions_neardup2_test.csv.

End-to-end answers are composed, not re-generated: when a checker blocks, the question gets the
memory-off prompt byte for byte (agent.answer), so its answer is the memory-off run's answer; when it
keeps, the prompt is the gated run's. Greedy decoding is deterministic run to run; the check is that
gated runs already equal off runs wherever the gate didn't fire (printed by `analyze`).

  python fit_gate.py run        # off / gated evaluations of data/questions_neardup2_test.csv (GPU)
  python fit_gate.py score      # cosine, cross-encoder and self-check scores for every set (GPU)
  python fit_gate.py analyze    # tune on dev, score on test -> runs/gemma3-4b-fitgate/analysis.md
"""

import os
import sys

import numpy as np
import pandas as pd

OUT = os.path.join("runs", "gemma3-4b-fitgate")
P3, P4 = os.path.join("runs", "gemma3-4b-twotrack"), os.path.join("runs", "gemma3-4b-phase4")
GATE = 0.7
CE_MODEL = "cross-encoder/quora-distilroberta-base"
from fit_check import SELF_PROMPT, self_margin as _self_margin  # noqa: E402,F401  (moved there for phase 13)
# name -> (questions CSV, store dir, off run, gated run or None (dev: no generation needed), role)
SETS = {
    "dev_para": ("data/questions_trivia_paraphrase.csv", P3, None, None, "keep"),
    "dev_neardup2": ("data/questions_neardup2_dev.csv", P3, None, None, "block"),
    "train": ("data/questions_trivia_v2.csv", P4, f"{P4}/train_off.csv", f"{P4}/train_gated.csv", "keep"),
    "paraphrase": ("data/questions_trivia_v2_paraphrase.csv", P4, f"{P4}/paraphrase_off.csv", f"{P4}/paraphrase_gated.csv", "keep"),
    "holdout": ("data/questions_trivia_v2_holdout.csv", P4, f"{P4}/holdout_off.csv", f"{P4}/holdout_gated.csv", "other"),
    "twohop": ("data/questions_twohop.csv", P4, "runs/gemma3-4b-twohop/twohop_off.csv", "runs/gemma3-4b-twohop/twohop_gated.csv", "other"),
    "neardup": ("data/questions_neardup.csv", P4, "runs/gemma3-4b-neardup/neardup_off.csv", "runs/gemma3-4b-neardup/neardup_gated.csv", "block"),
    "neardup2": ("data/questions_neardup2_test.csv", P4, f"{OUT}/neardup2_off.csv", f"{OUT}/neardup2_gated.csv", "block"),
}


def run():
    sys.path.insert(0, ".")
    from run_phase78 import run_all
    run_all(OUT, "data/questions_neardup2_test.csv",
            {"off": ["--no-memory"], "gated": ["--memory-mode", "corrections", "--gate", str(GATE)]}, "neardup2")


def top1(questions, store):
    """Top-1 stored correction by MiniLM cosine, as memory.retrieve_corrections ranks them."""
    from llm_client import embed
    corr = pd.read_csv(os.path.join(store, "corrections.csv"))
    S = np.array([embed(q) for q in corr["question"]])
    S /= np.linalg.norm(S, axis=1, keepdims=True)
    Q = np.array([embed(q) for q in questions])
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    sims = Q @ S.T
    j = sims.argmax(1)
    return corr.iloc[j].reset_index(drop=True), sims[np.arange(len(questions)), j]


def score():
    os.environ.setdefault("LLM_BACKEND", "local")
    import torch
    from sentence_transformers import CrossEncoder
    from llm_client import load_local
    os.makedirs(OUT, exist_ok=True)
    ce = CrossEncoder(CE_MODEL)
    model, tok = load_local()

    def self_margin(stored_q, stored_a, q):
        return _self_margin(model, tok, stored_q, stored_a, q)

    for name, (qfile, store, *_rest) in SETS.items():
        path = os.path.join(OUT, f"scores_{name}.csv")
        if os.path.exists(path) or not os.path.exists(qfile):
            continue
        df = pd.read_csv(qfile)
        top, sims = top1(df["question"].tolist(), store)
        rows = []
        fired = sims >= GATE
        ces = ce.predict([(a, b) for a, b in zip(top["question"], df["question"])], batch_size=32)
        for i, r in enumerate(df.itertuples()):
            m, first = self_margin(top["question"][i], top["correct_answer"][i], r.question) if fired[i] else (np.nan, "")
            rows.append({"question": r.question, "top1_id": int(top["id"][i]), "top1_question": top["question"][i],
                         "top1_answer": top["correct_answer"][i], "cos": float(sims[i]), "fired": bool(fired[i]),
                         "own": getattr(r, "source_question", r.question) == top["question"][i],
                         "ce": float(ces[i]), "self_margin": m, "self_first_token": first})
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"{name}: {len(rows)} scored, gate fired on {fired.sum()} -> {path}", flush=True)


def analyze():
    from grader import grade
    lines = []

    def out(s=""):
        print(s)
        lines.append(s)

    sc = {n: pd.read_csv(os.path.join(OUT, f"scores_{n}.csv")) for n in SETS if os.path.exists(os.path.join(OUT, f"scores_{n}.csv"))}
    out("# Phase 11 — fit-checking gate (generated by fit_gate.py analyze)\n")
    # dev: paraphrases and near-duplicates whose own source correction cleared the 0.7 gate
    keep = sc["dev_para"].query("fired and own")
    block = sc["dev_neardup2"].query("fired and own")
    out(f"Dev: {len(keep)} paraphrases to keep, {len(block)} near-duplicates to block (own correction top-1, cos >= {GATE}).\n")

    def best_threshold(col):
        grid = np.unique(np.concatenate([keep[col], block[col]]))
        accs = [((keep[col] >= t).mean() + (block[col] < t).mean()) / 2 for t in grid]
        return float(grid[int(np.argmax(accs))]), float(max(accs))

    th = {}
    for col in ("cos", "ce"):
        th[col], acc = best_threshold(col)
        out(f"- dev-tuned {col} threshold {th[col]:.4f}: keeps {(keep[col] >= th[col]).mean():.1%}, "
            f"blocks {(block[col] < th[col]).mean():.1%} (balanced {acc:.1%})")
    out(f"- self-check (margin > 0, untuned): keeps {(keep['self_margin'] > 0).mean():.1%}, "
        f"blocks {(block['self_margin'] <= 0).mean():.1%}\n")

    def decide(s, checker):
        if checker == "gate":
            return s["fired"].values
        if checker == "minilm":
            return (s["fired"] & (s["cos"] >= th["cos"])).values
        if checker == "ce":
            return (s["fired"] & (s["ce"] >= th["ce"])).values
        return (s["fired"] & (s["self_margin"] > 0)).values

    checkers = ("gate", "minilm", "ce", "self")
    out("## Separation on test (own correction top-1 and cleared 0.7)\n")
    out("| checker | keeps paraphrases | keeps train | blocks phase 8 near-dups | blocks phase 10 near-dups |")
    out("|---|---|---|---|---|")
    for c in checkers[1:]:
        cells = []
        for n, want in (("paraphrase", 1), ("train", 1), ("neardup", 0), ("neardup2", 0)):
            if n not in sc:
                cells.append("–")
                continue
            s = sc[n][sc[n]["fired"] & sc[n]["own"]]
            d = decide(s, c)
            cells.append(f"{(d if want else ~d).mean():.1%} of {len(s)}")
        out(f"| {c} | " + " | ".join(cells) + " |")

    out("\n## End to end on test (answers composed from the off and gated runs)\n")
    out("| checker | set | accuracy | fixed (of wrong off) | broke (of right off) | copy harm |")
    out("|---|---|---|---|---|---|")
    for n, (qfile, _store, off_p, gated_p, _role) in SETS.items():
        if off_p is None or n not in sc or not os.path.exists(gated_p):
            continue
        q = pd.read_csv(qfile)
        off = pd.read_csv(off_p).drop_duplicates("question").set_index("question")
        gat = pd.read_csv(gated_p).drop_duplicates("question").set_index("question")
        s = sc[n].set_index("question").loc[q["question"]]
        same = [str(off.loc[x, "answer"]) == str(gat.loc[x, "answer"]) for x in q["question"][~s["fired"].values]]
        out(f"| *{n}: gate didn't fire on {len(same)}; gated answer = off answer on {sum(same)}* | | | | | |")
        for c in checkers:
            use = decide(s.reset_index(), c)
            right = np.array([gat.loc[x, "correct"] if u else off.loc[x, "correct"] for x, u in zip(q["question"], use)])
            base = off.loc[q["question"], "correct"].values
            cell_copy = "–"
            if "source_aliases" in q:
                ans = [str(gat.loc[x, "answer"]) if u else str(off.loc[x, "answer"]) for x, u in zip(q["question"], use)]
                cell_copy = str(sum(grade(x, a, al)[0] for x, a, al in zip(q["question"], ans, q["source_aliases"])))
            out(f"| {c} | {n} | {right.mean():.1%} | {int(((right == 1) & (base == 0)).sum())} | "
                f"{int(((right == 0) & (base == 1)).sum())} | {cell_copy} |")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"run": run, "score": score, "analyze": analyze}[sys.argv[1]]()
