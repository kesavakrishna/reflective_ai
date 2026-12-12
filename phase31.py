"""Phase 31: LoRA fine-tuning on many wordings of each fact. See RESULTS.md ("Phase 31 design").

  python phase31.py run       # memory-off baseline, then train + evaluate lora-1, lora-9, placebo-9 -> runs/gemma3-4b-phase31/
  python phase31.py analyze   # -> runs/gemma3-4b-phase31/analysis.md
Resumable: an arm whose eval files all exist is skipped.
"""

import math
import os
import sys

os.environ.update({"LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join("runs", "gemma3-4b-phase31")
CORR = os.path.join("runs", "gemma3-4b-phase4", "corrections.csv")
REWORD = "data/rewordings_trivia_v2_n8.csv"
PLACEBO = os.path.join("runs", "gemma3-4b-subject", "placebo_targets.csv")  # phase 12's derangement, so placebos compare
SETS = {"train": "data/questions_trivia_v2.csv", "paraphrase": "data/questions_trivia_v2_paraphrase.csv",
        "holdout": "data/questions_trivia_v2_holdout.csv", "twohop": "data/questions_twohop.csv", "direct": "data/questions_twohop_direct.csv"}
ARM_SETS = ("train", "paraphrase", "holdout", "twohop")
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
R, ALPHA, LR, BATCH, EPOCHS, SEED = 16, 32, 2e-4, 8, 5, 0
MICRO = 2  # 4 micro-batches of 2 per step of 8: at 4 the activations spill past 8 GB (16 s vs 6 s a step)


def contexts(arm):
    corr = pd.read_csv(CORR)
    ans = dict(zip(corr["question"], corr["correct_answer"].astype(str)))
    if arm == "placebo-9":
        p = pd.read_csv(PLACEBO)
        ans = dict(zip(p["question"], p["placebo_answer"].astype(str)))
    rows = [(q, ans[q]) for q in corr["question"]]
    if arm != "lora-1":
        rw = pd.read_csv(REWORD).dropna()
        rows += [(r.rewording, ans[r.source_question]) for r in rw.itertuples()]
    return rows


def steps():
    return math.ceil(len(contexts("lora-9")) / BATCH) * EPOCHS


def attach(model):
    import torch

    class LoRA(torch.nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base, self.s = base, ALPHA / R
            self.A = torch.nn.Parameter(torch.randn(R, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
            self.B = torch.nn.Parameter(torch.zeros(base.out_features, R, device=base.weight.device))

        def forward(self, x):
            return self.base(x) + (x @ self.A.T.to(x.dtype)) @ (self.B.T * self.s).to(x.dtype)  # bf16 compute, fp32 params

    torch.manual_seed(SEED)
    undo = []
    for layer in model.model.language_model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for n in TARGETS:
                if hasattr(parent, n):
                    base = getattr(parent, n)
                    setattr(parent, n, LoRA(base))
                    undo.append((parent, n, base))
    return undo


def detach(undo):
    for parent, n, base in undo:
        setattr(parent, n, base)


def train(E, rows, log, enc=None, n_steps=None, lr=LR):
    """enc / n_steps / lr: phase 40 passes its own pre-encoded (prompt ids, target ids) pairs and schedule."""
    import torch
    model, tok = E.model, E.tok
    params = [p for m in model.modules() if hasattr(m, "A") and hasattr(m, "B") for p in (m.A, m.B)]
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    head, softcap = model.lm_head, getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    if enc is None:
        enc = []
        for q, a in rows:
            ids, _ = E.encode(q)
            enc.append((ids, E.target_ids(a)))
    rng = np.random.default_rng(SEED)
    order, k, n_steps = [], 0, n_steps or steps()
    model.train(False)  # no dropout; LoRA params still get gradients
    for step in range(n_steps):
        opt.zero_grad()
        tot = 0.0
        for _ in range(BATCH // MICRO):
            batch = []
            for _ in range(MICRO):
                if k >= len(order):
                    order, k = list(rng.permutation(len(enc))), 0
                batch.append(enc[order[k]])
                k += 1
            L = max(len(p) + len(t) for p, t in batch)
            ids = torch.zeros((MICRO, L), dtype=torch.long)
            att = torch.zeros((MICRO, L), dtype=torch.long)
            lab = torch.full((MICRO, L), -100, dtype=torch.long)
            for i, (p, t) in enumerate(batch):  # right padding; labels on the answer tokens only
                seq = p + t
                ids[i, :len(seq)] = torch.tensor(seq)
                att[i, :len(seq)] = 1
                lab[i, len(p):len(seq)] = torch.tensor(t)
            ids, att, lab = ids.to(E.dev), att.to(E.dev), lab.to(E.dev)
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state
            sel = lab[:, 1:] != -100  # position j predicts token j + 1
            logits = head(h[:, :-1][sel]).float()
            if softcap:
                logits = torch.tanh(logits / softcap) * softcap
            loss = torch.nn.functional.cross_entropy(logits, lab[:, 1:][sel]) / (BATCH // MICRO)
            loss.backward()
            tot += loss.item()
        opt.step()
        if step % 25 == 0 or step == n_steps - 1:
            print(f"  step {step + 1}/{n_steps} loss {tot:.4f}", flush=True)
            log.append((step + 1, tot))
    for p in params:
        p.requires_grad_(False)


def run():
    import torch
    import weight_edit as we
    os.makedirs(OUT, exist_ok=True)
    E = we.Editor(layers=())  # phase 5's eval pipeline, no layer dequantized
    for s in SETS:
        p = os.path.join(OUT, f"{s}_off.csv")
        if not os.path.exists(p):
            E.run_set(SETS[s], p)
    for arm in ("lora-9", "lora-1", "placebo-9"):
        if all(os.path.exists(os.path.join(OUT, f"{s}_{arm}.csv")) for s in ARM_SETS):
            continue
        rows = contexts(arm)
        print(f"{arm}: {len(rows)} contexts, {steps()} steps", flush=True)
        undo = attach(E.model)
        with torch.no_grad():  # B = 0, so the adapter must leave the model's output unchanged before training
            ids, _ = E.encode(rows[0][0])
            x = torch.tensor([ids], device=E.dev)
            on = E.model(input_ids=x).logits[0, -1]
            detach(undo)
            off = E.model(input_ids=x).logits[0, -1]
            assert torch.equal(on, off), "LoRA at init changed the output"
            undo = attach(E.model)
        log = []
        train(E, rows, log)
        pd.DataFrame(log, columns=["step", "loss"]).to_csv(os.path.join(OUT, f"loss_{arm}.csv"), index=False)
        for s in ARM_SETS:
            E.run_set(SETS[s], os.path.join(OUT, f"{s}_{arm}.csv"))
        detach(undo)
        torch.cuda.empty_cache()
    print("done", flush=True)


def analyze():
    from analyze_phase12 import fixed_broke, load, pct
    from grader import grade
    from llm_client import embed
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    corr = pd.read_csv(CORR)
    edited = set(corr["question"])
    para = pd.read_csv(SETS["paraphrase"])
    para_c = para[para["source_question"].isin(edited)]
    ctx = {}  # fact -> unit embeddings of its lora-9 training contexts
    for q, src in [(q, q) for q in edited] + [(r.rewording, r.source_question) for r in pd.read_csv(REWORD).dropna().itertuples()]:
        ctx.setdefault(src, []).append(np.array(embed(q)))
    far = [r.question for r in para_c.itertuples() if max(np.array(ctx[r.source_question]) @ np.array(embed(r.question))) < 0.9]
    items = pd.read_csv(SETS["twohop"])
    items["direct_question"] = pd.read_csv(SETS["direct"])["question"].values
    off = {s: load(OUT, s, "off") for s in SETS}
    tw = [r.question for r in items.itertuples() if off["direct"].loc[r.direct_question, "correct"] == 1 and off["twohop"].loc[r.question, "correct"] == 0]
    out("# Phase 31 — LoRA fine-tuning on many wordings of each fact (generated by phase31.py analyze)\n")
    out(f"Contexts: lora-1 {len(contexts('lora-1'))}, lora-9 / placebo-9 {len(contexts('lora-9'))}; {steps()} steps each. "
        f"Paraphrases of corrected facts: {len(para_c)}, of which {len(far)} are below 0.9 cosine to every training context.\n")
    out("| arm | edit fixed | paraphrase fixed | paraphrase fixed (< 0.9 cos) | two-hop targets fixed | held-out broke | train broke (not edited) |")
    out("|---|---|---|---|---|---|---|")
    R_ = {}
    for arm in ("lora-1", "lora-9", "placebo-9"):
        on = {s: load(OUT, s, arm) for s in ARM_SETS}
        e = fixed_broke(off["train"], on["train"], edited)
        p = fixed_broke(off["paraphrase"], on["paraphrase"], para_c["question"])
        pf = fixed_broke(off["paraphrase"], on["paraphrase"], far)
        t = int(sum(on["twohop"].loc[x, "correct"] for x in tw))
        h = fixed_broke(off["holdout"], on["holdout"])
        nb = fixed_broke(off["train"], on["train"], set(off["train"].index) - edited)
        R_[arm] = dict(e=e, p=p, pf=pf, t=t, h=h)
        out(f"| {arm} | {pct(e['fixed'], e['wrong_off'])} | {pct(p['fixed'], p['wrong_off'])} | {pct(pf['fixed'], pf['wrong_off'])} | "
            f"{t} / {len(tw)} | {h['broke']} / {h['right_off']} | {nb['broke']} / {nb['right_off']} |")
    pl = pd.read_csv(PLACEBO)
    on = load(OUT, "train", "placebo-9")
    inst = sum(grade(r.question, str(on.loc[r.question, "answer"]), str(r.placebo_answer))[0] for r in pl.itertuples())
    out(f"\nPlacebo-9 answers carrying its shuffled answer on the original questions: {inst} / {len(pl)}.\n")
    L9, L1 = R_["lora-9"], R_["lora-1"]
    rate = lambda d: d["fixed"] / d["wrong_off"] if d["wrong_off"] else float("nan")  # noqa: E731
    out("## Predictions\n")
    out(f"**P1 (lora-9 edit fixed >= 100):** {L9['e']['fixed']} -> {'holds' if L9['e']['fixed'] >= 100 else 'fails'}")
    ok2 = rate(L9["p"]) >= 0.5 and rate(L9["pf"]) >= 0.35
    out(f"**P2 (paraphrase transfer >= 50%, and >= 35% below 0.9 cos):** {rate(L9['p']):.0%}, {rate(L9['pf']):.0%} -> {'holds' if ok2 else 'fails'}")
    d3 = rate(L9["p"]) - rate(L1["p"])
    out(f"**P3 (lora-9 transfer >= lora-1 + 15 points):** {rate(L9['p']):.0%} vs {rate(L1['p']):.0%} ({d3 * 100:+.0f}) -> {'holds' if d3 >= 0.15 else 'fails'}")
    out(f"**P4 (two-hop targets fixed >= 10 / {len(tw)}):** {L9['t']} -> {'holds' if L9['t'] >= 10 else 'fails'}")
    out(f"**P5 (held-out broken <= 16):** {L9['h']['broke']} -> {'holds' if L9['h']['broke'] <= 16 else 'fails'}")
    out(f"**P6 (placebo installs >= 80 / 119):** {inst} -> {'holds' if inst >= 80 else 'fails'}")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"run": run, "analyze": analyze}[sys.argv[1]]()
