"""Phase 40: distil the 12B's step answers into the 4B with a small LoRA. See RESULTS.md ("Phase 40 design").

  python phase40.py run       # build the training set, train, evaluate -> runs/gemma3-4b-phase40/
  python phase40.py analyze   # -> runs/gemma3-4b-phase40/analysis.md
"""

import math
import os
import sys
import types

os.environ.update({"LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})

import pandas as pd  # noqa: E402

OUT = os.path.join("runs", "gemma3-4b-phase40")
P4 = os.path.join("runs", "gemma3-4b-phase4")
P24D, P25D = os.path.join("runs", "gemma3-4b-phase24"), os.path.join("runs", "gemma3-4b-phase25")
HELD_STORE = os.path.normpath(P4)  # the store whose items are never trained on: the "unseen store" test
R, ALPHA, LR, EPOCHS = 8, 16, 2e-4, 3


def train_set(test_q):
    """(question, step prompt, 12B answer, store) for phase 24 / 25 step items the 12B answered right, minus the held-out
    store and phase 28's test questions."""
    import phase24 as P24
    import phase25 as P25
    from agent import build_prompt
    src = [(t, p, store, os.path.join(P24D, f"g12step_{t}.csv")) for t, (p, _q, _o, store) in P24.step_sets().items()]
    src += [(t, os.path.join(P25D, f"{t}_step.csv"), P25.STORES[t.split("_")[1]], os.path.join(P25D, f"g12step_{t}.csv")) for t in P25.sets()]
    rows = []
    for t, p, store, g in src:
        if os.path.normpath(store) == HELD_STORE or not os.path.exists(g):
            continue
        s = pd.read_csv(p, keep_default_na=False).drop_duplicates("question").set_index("question")
        C = P24.corrections(store)
        for r in pd.read_csv(g, keep_default_na=False).itertuples():
            if int(r.correct) != 1 or r.question in test_q or r.question not in s.index:
                continue
            corr = P24._corr_dicts(C, P24.ids(s.at[r.question, "retrieved_correction_ids"]))
            rows.append({"set": t, "store": os.path.basename(store), "question": r.question,
                         "prompt": build_prompt(r.question, [], corr, style="step"), "target": r.answer})
    return pd.DataFrame(rows).drop_duplicates("question").reset_index(drop=True)


def train_lora(tr):
    """Phase 31's LoRA, attached to the local 4B and trained on tr's (prompt, target). Returns (model, tok, undo, loss log)."""
    import torch
    import phase31 as P31
    from llm_client import load_local
    model, tok = load_local()
    model.requires_grad_(False)
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    chat = lambda p: tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True),  # noqa: E731
                         add_special_tokens=False)["input_ids"]
    enc = [(chat(p), tok(str(a), add_special_tokens=False)["input_ids"] + [eot]) for p, a in zip(tr["prompt"], tr["target"])]
    P31.R, P31.ALPHA = R, ALPHA  # attach() reads phase 31's module-level rank and alpha
    undo = P31.attach(model)
    with torch.no_grad():  # B = 0, so the adapter must leave the output unchanged before training
        x = torch.tensor([enc[0][0]], device=model.device)
        on = model(input_ids=x).logits[0, -1]
        P31.detach(undo)
        assert torch.equal(on, model(input_ids=x).logits[0, -1]), "LoRA at init changed the output"
        undo = P31.attach(model)
    log, n_steps = [], math.ceil(len(enc) / P31.BATCH) * EPOCHS
    P31.train(types.SimpleNamespace(model=model, tok=tok, dev=model.device), None, log, enc=enc, n_steps=n_steps, lr=LR)
    return model, tok, undo, log


def run():
    import phase24 as P24
    import phase31 as P31
    from phase30 import items
    from agent import build_prompt
    from grader import grade
    from llm_client import generate
    os.makedirs(OUT, exist_ok=True)
    test = items()
    tr = train_set(set(test["question"]))
    tr.to_csv(os.path.join(OUT, "train.csv"), index=False)
    print(f"train: {len(tr)} items, {tr['store'].value_counts().to_dict()}", flush=True)
    model, tok, undo, log = train_lora(tr)
    pd.DataFrame(log, columns=["step", "loss"]).to_csv(os.path.join(OUT, "loss.csv"), index=False)
    # the trained 4B on the training prompts (does it fit?), phase 28's step items, their memory-off form, and phase 4's held-out
    C = {s: P24.corrections(s) for s in test["store"].unique()}
    fit = [int(grade(q, generate(p).strip(), a)[0]) for q, p, a in zip(tr["question"].head(60), tr["prompt"].head(60), tr["target"].head(60))]
    pd.DataFrame({"question": tr["question"].head(60), "fit": fit}).to_csv(os.path.join(OUT, "train_fit.csv"), index=False)
    rows = []
    for r in test.itertuples():
        corr = P24._corr_dicts(C[r.store], P24.ids(r.ids))
        s = generate(build_prompt(r.question, [], corr, style="step")).strip()
        o = generate(build_prompt(r.question, [], [])).strip()
        rows.append({"kind": r.kind, "set": r.set, "question": r.question, "step_answer": s, "step_correct": int(grade(r.question, s, r.expected)[0]),
                     "step_copy": int(grade(r.question, s, r.alias)[0]), "off_answer": o, "off_correct": int(grade(r.question, o, r.expected)[0])})
        if len(rows) % 25 == 0:
            print(f"test {len(rows)} / {len(test)}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "test.csv"), index=False)
    ho = pd.read_csv(os.path.join(P4, "holdout_off.csv"), keep_default_na=False).drop_duplicates("question")
    hr = []
    for r in ho.itertuples():
        a = generate(build_prompt(r.question, [], [])).strip()
        hr.append({"question": r.question, "answer": a, "correct": int(grade(r.question, a, r.expected_answer)[0]), "before": int(r.correct)})
    pd.DataFrame(hr).to_csv(os.path.join(OUT, "holdout.csv"), index=False)
    P31.detach(undo)
    print("done", flush=True)


def analyze():
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    tr = pd.read_csv(os.path.join(OUT, "train.csv"), keep_default_na=False)
    fit = pd.read_csv(os.path.join(OUT, "train_fit.csv"))
    T = pd.read_csv(os.path.join(OUT, "test.csv"), keep_default_na=False)
    B = pd.read_csv(os.path.join("runs", "gemma3-4b-phase30", "answers.csv"), keep_default_na=False).drop_duplicates("question").set_index("question")
    H = pd.read_csv(os.path.join(OUT, "holdout.csv"))
    loss = pd.read_csv(os.path.join(OUT, "loss.csv"))
    for c in ("step_correct", "step_copy", "correct12", "off_correct"):
        T[f"b_{c}"] = [int(B.at[q, c]) for q in T["question"]]
    T["unseen"] = T["set"] == "p4"
    out("# Phase 40 — distilling the 12B's step answers into the 4B (generated by phase40.py analyze)\n")
    out(f"Training set: {len(tr)} step items the 12B answered right (stores {tr['store'].value_counts().to_dict()}); "
        f"{len(loss) and int(loss['step'].max())} steps, loss {loss['loss'].iloc[0]:.3f} -> {loss['loss'].iloc[-1]:.3f}. "
        f"On 60 of its own training prompts the trained 4B gives the 12B's answer on {int(fit['fit'].sum())}.\n")
    out("Test: phase 28's step-labelled items (the 4B baseline is phase 30's plain step arm, same prompts).\n")
    out("| test items | n | 4B before | 4B + LoRA | 12B | copies before -> after | memory-off before -> after |")
    out("|---|---|---|---|---|---|---|")
    for name, d in (("unseen store (p4)", T[T["unseen"]]), ("seen stores (p3, p13)", T[~T["unseen"]]), ("all", T)):
        th = d["kind"] == "twohop"
        out(f"| {name} | {len(d)} | {d['b_step_correct'].mean():.1%} | {d['step_correct'].mean():.1%} | {d['b_correct12'].mean():.1%} | "
            f"{int(d.loc[th, 'b_step_copy'].sum())} -> {int(d.loc[th, 'step_copy'].sum())} | {d['b_off_correct'].mean():.1%} -> {d['off_correct'].mean():.1%} |")
    knew = H[H["before"] == 1]
    broke, fixed = int((knew["correct"] == 0).sum()), int(((H["before"] == 0) & (H["correct"] == 1)).sum())
    out(f"\nPhase 4 held-out, memory off: {H['before'].mean():.1%} -> {H['correct'].mean():.1%}; broke {broke} of {len(knew)} it knew, fixed {fixed}.\n")
    out("## Predictions\n")
    u = T[T["unseen"]]
    g1 = u["step_correct"].mean() - u["b_step_correct"].mean()
    out(f"**P1 (unseen store: step accuracy +10 points or more):** {u['b_step_correct'].mean():.1%} -> {u['step_correct'].mean():.1%} "
        f"({g1 * 100:+.1f}) -> {'holds' if g1 >= 0.10 else 'fails'}")
    gap = u["b_correct12"].mean() - u["b_step_correct"].mean()
    c2 = g1 / gap if gap > 0 else float("nan")
    out(f"**P2 (unseen store: closes at least half the gap to the 12B):** {c2:.0%} of {gap * 100:.1f} points -> {'holds' if c2 >= 0.5 else 'fails'}")
    th = T["kind"] == "twohop"
    c0, c1 = int(T.loc[th, "b_step_copy"].sum()), int(T.loc[th, "step_copy"].sum())
    out(f"**P3 (two-hop copies of the stored answer at most halve):** {c0} -> {c1} -> {'holds' if c1 <= c0 / 2 else 'fails'}")
    out(f"**P4 (memory-off collateral: at most 10 of the {len(knew)} held-out answers it knew are broken):** {broke} -> {'holds' if broke <= 10 else 'fails'}")
    s = T[~T["unseen"]]
    g5 = s["step_correct"].mean() - s["b_step_correct"].mean()
    out(f"**P5 (a skill, not facts: seen-store gain within 5 points of unseen-store gain):** seen {g5 * 100:+.1f}, unseen {g1 * 100:+.1f} -> "
        f"{'holds' if abs(g5 - g1) <= 0.05 else 'fails'}")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"run": run, "analyze": analyze}[sys.argv[1]]()
