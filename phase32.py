"""Phase 32: steering vectors on the 4B's step answers. See RESULTS.md ("Phase 32 design").

  python phase32.py fit       # layer-20 class means on phase 29's items -> runs/gemma3-4b-phase32/dirs.npz
  python phase32.py run       # ablate-copy and add-compose on phase 30's items -> answers.csv (plain = phase 30's)
  python phase32.py analyze   # -> runs/gemma3-4b-phase32/analysis.md
"""

import os
import sys

os.environ.update({"LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import phase24 as P24  # noqa: E402

OUT = os.path.join("runs", "gemma3-4b-phase32")
LAYER = 20


def _out(o):
    return o[0] if isinstance(o, tuple) else o


def _swap(o, h):
    return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h


def _enc(tok, model, prompt):
    return tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True,
                                   return_tensors="pt", return_dict=True).to(model.device)


def fit():
    import torch
    import phase29 as P29
    from agent import build_prompt
    from llm_client import load_local
    os.makedirs(OUT, exist_ok=True)
    df = P29.items()
    model, tok = load_local()
    layer = model.model.language_model.layers[LAYER]
    cap = {}
    h = layer.register_forward_hook(lambda m, i, o: cap.__setitem__("h", _out(o)[0, -1].float().cpu()))
    C = {s: P24.corrections(s) for s in df["store"].unique()}
    H = []
    for i, r in enumerate(df.itertuples()):
        with torch.no_grad():
            model(**_enc(tok, model, build_prompt(r.question, [], P24._corr_dicts(C[r.store], P24.ids(r.ids)), style="step")))
        H.append(cap["h"].numpy())
        if i % 100 == 0:
            print(f"[{i}/{len(df)}]", flush=True)
    h.remove()
    H, cls = np.stack(H), df["class"].values
    mu = {c: H[cls == c].mean(0) for c in ("composed", "copy", "other")}
    c = mu["copy"] - mu["composed"]
    np.savez(os.path.join(OUT, "dirs.npz"), copy_dir=c / np.linalg.norm(c), compose_vec=mu["composed"] - mu["other"],
             **{f"mean_{k}": v for k, v in mu.items()}, mean_norm=np.linalg.norm(H, axis=1).mean())
    print({k: int((cls == k).sum()) for k in mu}, "| |copy diff|", round(float(np.linalg.norm(c)), 2),
          "| |compose vec|", round(float(np.linalg.norm(mu["composed"] - mu["other"])), 2),
          "| mean |h|", round(float(np.linalg.norm(H, axis=1).mean()), 2), flush=True)


def run():
    import torch
    import phase30 as P30
    from agent import build_prompt
    from grader import grade
    from llm_client import LOCAL_MAX_NEW_TOKENS, load_local
    z = np.load(os.path.join(OUT, "dirs.npz"))
    out_p = os.path.join(OUT, "answers.csv")
    df = P30.items()
    done = set(pd.read_csv(out_p, keep_default_na=False)["question"]) if os.path.exists(out_p) else set()
    model, tok = load_local()
    layer = model.model.language_model.layers[LAYER]
    dev = model.device
    cdir = torch.tensor(z["copy_dir"], device=dev, dtype=torch.float32)
    cvec = torch.tensor(z["compose_vec"], device=dev, dtype=torch.float32)
    mu = (202 * z["mean_composed"] + 35 * z["mean_copy"] + 272 * z["mean_other"]) / 509  # class sizes from fit()
    mu_c = float(torch.tensor(mu, device=dev, dtype=torch.float32) @ cdir)
    mode = {"arm": None, "proj": None}

    def hook(m, i, o):
        h = _out(o)
        if mode["proj"] is None:
            mode["proj"] = float(h[0, -1].float() @ cdir)
        if mode["arm"] is None:
            return o
        # mean-centred ablation, and never at BOS: plain projection-out turned every answer to gibberish (24 / 24, kept in
        # answers_bos_ablation_gibberish.csv), with or without BOS, because c overlaps the residual's large constant part
        s = 1 if h.shape[1] > 1 else 0
        hf = h[:, s:].float()
        hf = hf - ((hf @ cdir) - mu_c)[..., None] * cdir if mode["arm"] == "ablate" else hf + cvec
        h = torch.cat([h[:, :s], hf.to(h.dtype)], 1)
        return _swap(o, h)

    hk = layer.register_forward_hook(hook)
    C = {s: P24.corrections(s) for s in df["store"].unique()}
    for i, r in enumerate(df.itertuples()):
        if r.question in done:
            continue
        enc = _enc(tok, model, build_prompt(r.question, [], P24._corr_dicts(C[r.store], P24.ids(r.ids)), style="step"))
        row = {"kind": r.kind, "set": r.set, "question": r.question}
        mode.update(arm=None, proj=None)
        with torch.no_grad():
            model(**enc)  # the plain projection at the last prompt token (prediction 1)
        row["proj"] = mode["proj"]
        for arm in ("ablate", "add"):
            mode.update(arm=arm)
            with torch.no_grad():
                o = model.generate(**enc, max_new_tokens=LOCAL_MAX_NEW_TOKENS, do_sample=False)[0, enc["input_ids"].shape[1]:]
            ans = tok.decode(o, skip_special_tokens=True).strip()
            row.update({f"{arm}_answer": ans, f"{arm}_correct": int(grade(r.question, ans, r.expected)[0]),
                        f"{arm}_copy": int(grade(r.question, ans, r.alias)[0])})
        pd.DataFrame([row]).to_csv(out_p, mode="a", header=not os.path.exists(out_p), index=False)
        if i % 25 == 0:
            print(f"[{i}/{len(df)}] {r.kind} ablate={row['ablate_correct']} add={row['add_correct']}", flush=True)
    hk.remove()
    print(f"{len(df)} items -> {out_p}", flush=True)


def analyze():
    from sklearn.metrics import roc_auc_score
    a = pd.read_csv(os.path.join(OUT, "answers.csv"), keep_default_na=False)
    p30 = pd.read_csv(os.path.join("runs", "gemma3-4b-phase30", "answers.csv"), keep_default_na=False).set_index("question")
    for c in ("step_answer", "step_correct", "step_copy", "off_correct"):
        a[c] = p30.loc[a["question"], c].values
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    out("# Phase 32 — steering vectors on the 4B's step answers (generated by phase32.py analyze)\n")
    out("| kind | items | arm | accuracy | copies | broke |")
    out("|---|---|---|---|---|---|")
    acc = {}
    for k in ("twohop", "neardup", "para"):
        m = a[a["kind"] == k]
        for arm, ok, cp in (("plain (phase 30)", "step_correct", "step_copy"), ("ablate-copy", "ablate_correct", "ablate_copy"),
                            ("add-compose", "add_correct", "add_copy")):
            acc[k, arm] = m[ok].mean()
            broke = int(((m[ok] == 0) & (m["off_correct"] == 1)).sum())
            out(f"| {k} | {len(m)} | {arm} | {m[ok].mean():.1%} | {int(m[cp].sum()) if k != 'para' else '–'} | {broke} |")
    t = a[a["kind"] == "twohop"]
    auc = roc_auc_score(t["step_copy"], t["proj"]) if t["step_copy"].nunique() == 2 else float("nan")
    c0, c1 = int(t["step_copy"].sum()), int(t["ablate_copy"].sum())
    d3 = acc["twohop", "add-compose"] - acc["twohop", "plain (phase 30)"]
    cost = a[a["kind"] != "twohop"]
    base = cost["step_correct"].mean()
    worst = min(cost["ablate_correct"].mean(), cost["add_correct"].mean()) - base
    out("\n## Predictions\n")
    out(f"**P1 (copy projection AUC >= 0.7 on test two-hop):** {auc:.3f} ({c0} copies) -> {'holds' if auc >= 0.7 else 'fails'}")
    out(f"**P2 (ablate-copy halves copies):** {c0} -> {c1} -> {'holds' if c1 <= c0 / 2 else 'fails'}")
    out(f"**P3 (add-compose two-hop >= plain + 5):** {acc['twohop', 'add-compose']:.1%} vs {acc['twohop', 'plain (phase 30)']:.1%} "
        f"({d3 * 100:+.1f}) -> {'holds' if d3 >= 0.05 else 'fails'}")
    out(f"**P4 (cost: near-dup + para within 5 points of plain for both arms):** plain {base:.1%}, ablate "
        f"{cost['ablate_correct'].mean():.1%}, add {cost['add_correct'].mean():.1%} -> {'holds' if worst >= -0.05 else 'fails'}")
    ch = {arm: int((t[f"{arm}_answer"] != t["step_answer"]).sum()) for arm in ("ablate", "add")}
    out(f"\nTwo-hop answers changed from plain: ablate {ch['ablate']} / {len(t)}, add {ch['add']} / {len(t)}.")
    for arm in ("ablate", "add"):
        w = int(((t["step_correct"] == 0) & (t[f"{arm}_correct"] == 1)).sum())
        lo = int(((t["step_correct"] == 1) & (t[f"{arm}_correct"] == 0)).sum())
        out(f"{arm}: {w} two-hop answers turned right, {lo} turned wrong.")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"fit": fit, "run": run, "analyze": analyze}[sys.argv[1]]()
