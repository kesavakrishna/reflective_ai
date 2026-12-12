"""Phase 29: a logit lens on the 4B's step answers to two-hop questions. See RESULTS.md ("Phase 29 design").

  python phase29.py capture    # one forward pass per item; ranks of bridge / answer first tokens per layer -> ranks.npz
  python phase29.py analyze    # -> runs/gemma3-4b-phase29/analysis.md
"""

import os
import sys

import numpy as np
import pandas as pd

import phase24 as P24

OUT = os.path.join("runs", "gemma3-4b-phase29")
P25D = os.path.join("runs", "gemma3-4b-phase25")
P25_STORES = {"p3": os.path.join("runs", "gemma3-4b-twotrack"), "p4": os.path.join("runs", "gemma3-4b-phase4"),
              "p13": os.path.join("runs", "gemma3-4b-phase13")}
SETS = {  # set -> (4B step run, questions with bridge aliases, store)
    "p11_twohop": (os.path.join(P24.P20, "p11_twohop_step.csv"), "data/questions_twohop.csv", P24.STORE_OF["p11"]),
    "p13_twohop": (os.path.join(P24.P20, "p13_twohop_step.csv"), "data/questions_twohop_v3.csv", P24.STORE_OF["p13"]),
    **{f"twohop25_{t}": (os.path.join(P25D, f"twohop25_{t}_step.csv"), f"data/questions_twohop25_{t}.csv", s) for t, s in P25_STORES.items()},
}
TOP, LATE = 10, 4


def name(aliases):
    a = str(aliases).split("|")[0].strip()
    a = a.title() if a.isupper() else a
    return a[4:] if a.lower().startswith("the ") else a


def items():
    from grader import grade
    rows = []
    for t, (step_p, q_p, store) in SETS.items():
        st = pd.read_csv(step_p, keep_default_na=False).drop_duplicates("question")
        q = pd.read_csv(q_p, keep_default_na=False).drop_duplicates("question").set_index("question")
        for r in st.itertuples():
            br = q.loc[r.question, "bridge_aliases"]
            cls = "copy" if grade(r.question, str(r.answer), br)[0] else "composed" if int(r.correct) else "other"
            rows.append({"set": t, "question": r.question, "answer": r.answer, "class": cls, "bridge": name(br),
                         "target": name(r.expected_answer), "ids": r.retrieved_correction_ids, "store": store})
    return pd.DataFrame(rows)


def capture():
    os.environ.update({"LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})
    import torch
    from agent import build_prompt
    from interp_capture import first_token
    from llm_client import load_local
    os.makedirs(OUT, exist_ok=True)
    df = items()
    model, tok = load_local()
    lm = model.model.language_model
    layers, norm, head = lm.layers, lm.norm, model.lm_head
    softcap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    cap = {}
    hooks = [l.register_forward_hook(lambda m, i, o, k=k: cap.__setitem__(k, (o[0] if isinstance(o, tuple) else o)[0, -1]))
             for k, l in enumerate(layers)]
    C = {s: P24.corrections(s) for s in df["store"].unique()}
    df["tok_a"] = [first_token(tok, x) for x in df["bridge"]]
    df["tok_b"] = [first_token(tok, x) for x in df["target"]]
    ra, rb, err = np.zeros((len(df), len(layers)), np.int32), np.zeros((len(df), len(layers)), np.int32), 0.0
    for i, r in enumerate(df.itertuples()):
        prompt = build_prompt(r.question, [], P24._corr_dicts(C[r.store], P24.ids(r.ids)), style="step")
        enc = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(model.device)
        cap.clear()
        with torch.no_grad():
            logits = model(**enc).logits[0, -1].float()
            lens = head(norm(torch.stack([cap[k] for k in range(len(layers))]))).float()
            if softcap:
                lens = torch.tanh(lens / softcap) * softcap
        err = max(err, (lens[-1] - logits).abs().max().item())  # the top layer must reproduce the real logits
        ra[i] = (lens > lens[:, [r.tok_a]]).sum(-1).cpu().numpy()
        rb[i] = (lens > lens[:, [r.tok_b]]).sum(-1).cpu().numpy()
        if i % 100 == 0:
            print(f"[{i}/{len(df)}] max top-layer lens error {err:.3f}", flush=True)
    for h in hooks:
        h.remove()
    np.savez_compressed(os.path.join(OUT, "ranks.npz"), rank_bridge=ra, rank_answer=rb)
    df.drop(columns=["ids", "store"]).to_csv(os.path.join(OUT, "items.csv"), index=False)
    print(f"{len(df)} items x {len(layers)} layers -> {OUT}; max top-layer lens error {err:.3f}", flush=True)


def analyze():
    df = pd.read_csv(os.path.join(OUT, "items.csv"), keep_default_na=False)
    z = np.load(os.path.join(OUT, "ranks.npz"))
    ra, rb = z["rank_bridge"], z["rank_answer"]
    L = ra.shape[1]
    keep = (df["tok_a"] != df["tok_b"]).values
    df, ra, rb = df[keep].reset_index(drop=True), ra[keep], rb[keep]
    df["bridge_surfaces"] = (ra[:, : L - LATE] < TOP).any(1)
    df["answer_present"] = (rb < TOP).any(1)
    first = np.where((rb < TOP).any(1), (rb < TOP).argmax(1), -1)
    df["answer_first_layer"] = first
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    out("# Phase 29 — a logit lens on the 4B's step answers to two-hop questions (generated by phase29.py analyze)\n")
    out(f"{keep.sum()} items ({(~keep).sum()} dropped: bridge and answer share a first token); {L} layers; top-{TOP}; "
        f"'surfaces' = before the last {LATE} layers.\n")
    out("| class | items | bridge surfaces | answer present | answer first in top-10 (median layer) | bridge best rank (median) | answer best rank (median) |")
    out("|---|---|---|---|---|---|---|")
    S = {}
    for c in ("composed", "copy", "other"):
        m = (df["class"] == c).values
        f = first[m][first[m] >= 0]
        S[c] = dict(n=int(m.sum()), bs=df.loc[m, "bridge_surfaces"].mean(), ap=df.loc[m, "answer_present"].mean())
        out(f"| {c} | {S[c]['n']} | {S[c]['bs']:.0%} | {S[c]['ap']:.0%} | {np.median(f) if len(f) else float('nan'):.0f} | "
            f"{np.median(ra[m].min(1)):.0f} | {np.median(rb[m].min(1)):.0f} |")
    out("")
    out("Median rank by layer (bridge / answer):\n")
    out("| layer | " + " | ".join(S) + " |")
    out("|---|" + "---|" * len(S))
    for l in sorted(set(range(0, L, 3)) | {L - 1}):
        out(f"| {l} | " + " | ".join(f"{np.median(ra[(df['class'] == c).values, l]):.0f} / {np.median(rb[(df['class'] == c).values, l]):.0f}"
                                     for c in S) + " |")
    out("")
    out("## Predictions\n")
    out(f"**P1 (composed: bridge surfaces in >= 50%):** {S['composed']['bs']:.0%} -> {'holds' if S['composed']['bs'] >= 0.5 else 'fails'}")
    d = S["composed"]["bs"] - S["other"]["bs"]
    out(f"**P2 (bridge surfaces >= 15 points more in composed than other-wrong):** {S['composed']['bs']:.0%} vs {S['other']['bs']:.0%} "
        f"({d * 100:+.0f}) -> {'holds' if d >= 0.15 else 'fails'}")
    out(f"**P3 (copy: answer present in <= 25%):** {S['copy']['ap']:.0%} -> {'holds' if S['copy']['ap'] <= 0.25 else 'fails'}")
    out("\nExamples (copy items with the answer present):\n")
    m = (df["class"] == "copy") & df["answer_present"]
    for r in df[m].head(8).itertuples():
        out(f"- {r.question[:90]} → said *{r.answer}* (bridge {r.bridge}; answer {r.target}, in top-10 from layer {r.answer_first_layer})")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"capture": capture, "analyze": analyze}[sys.argv[1]]()
