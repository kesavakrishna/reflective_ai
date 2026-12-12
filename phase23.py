"""Phase 23: an edit trained for use, not recall. See RESULTS.md ("Phase 23 design").

Phase 12's subject-keyed edit (layer 8, lam 1e4, clamp 2, WD 0.5) with one change in what each fact's delta is
trained on: NLL(A | original question) + NLL(U's answer | U), where U is a training two-hop question that uses A
as a step (build_twohop_use.py). The delta is added at the subject's last token in both prompts, and the key
is the mean of the two keys. Facts whose subject span isn't in U (or that have no span, or no U) keep phase
12's single-context training and key.

  python phase23.py test      # deltas, edit, every eval set -> runs/gemma3-4b-phase23/
  python phase23.py analyze   # -> runs/gemma3-4b-phase23/analysis.md
"""

import math
import os
import shutil
import sys

import subject_edit as se  # sets weight_edit.CLAMP = 2.0, as in phase 12
import weight_edit as we

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

OUT = os.path.join("runs", "gemma3-4b-phase23")
P12 = se.OUT
LAYER, LAM = 8, 1e4
TAG = f"use_c{we.CLAMP:g}"
SETS = {"train": "data/questions_trivia_v2.csv", "paraphrase": "data/questions_trivia_v2_paraphrase.csv",
        "holdout": "data/questions_trivia_v2_holdout.csv", "twohop": "data/questions_twohop.csv",
        "direct": "data/questions_twohop_direct.csv", "use": "data/questions_twohop_use.csv"}


class UseEditor(se.SubjectEditor):
    def span_pos(self, question, span):
        """Last token of `span` inside the question part of the eval prompt, or None if it isn't there."""
        if span in ("NONE", ""):
            return None
        text = self.text(question)
        start = text.rindex("Question: ") + len("Question: ")
        i = text.lower().find(span.lower(), start)
        if i < 0:
            return None
        end = i + len(span)
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], max(j for j, (s, _) in enumerate(enc["offset_mapping"]) if s < end)

    def compute_delta_use(self, question, answer, use_q, use_a, layer):
        ids, pos = self.encode(question)
        ctx = [(ids, pos, self.target_ids(answer))]
        found = self.span_pos(use_q, self.spans.get(question, "NONE")) if use_q else None
        if found:
            ctx.append((found[0], found[1], self.target_ids(use_a)))
        keys, m0 = [], None
        for c_ids, c_pos, _ in ctx:
            cap = {layer: []}
            with torch.no_grad():
                self._forward(c_ids, capture=cap, stop_after=layer)
            keys.append(cap[layer][0][0][c_pos].clone())
            if m0 is None:
                m0 = cap[layer][0][1][c_pos].clone()
        scale = m0.norm() / math.sqrt(m0.numel())
        u = torch.zeros_like(m0, requires_grad=True)
        opt = torch.optim.Adam([u], lr=we.LR)
        for step in range(we.STEPS):
            delta = u * scale
            nlls, pmin = [], 1.0
            for c_ids, c_pos, tgt in ctx:
                full = c_ids + tgt
                logits = self._forward(full, layer=layer, pos=c_pos, delta=delta)[len(c_ids) - 1:len(full) - 1].float()
                lp = torch.log_softmax(logits, -1).gather(1, torch.tensor(tgt, device=self.dev)[:, None])
                nlls.append(-lp.mean())
                pmin = min(pmin, float(lp.exp().min()))
            nll = torch.stack(nlls).mean()
            if pmin > 0.9:
                break
            loss = nll + we.WD * (delta.norm() / m0.norm()) ** 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                d = u * scale
                if d.norm() > we.CLAMP * m0.norm():
                    u.mul_(we.CLAMP * m0.norm() / d.norm())
        return torch.stack(keys).mean(0), (u * scale).detach(), float(nll.detach()), step, len(ctx)

    def deltas_use(self, corr, use, layer, tag):
        path = os.path.join(we.CACHE, f"deltas_{tag}_wd{we.WD:g}_L{layer}.pt")
        part = path + ".partial"
        if os.path.exists(path):
            return torch.load(path, map_location=self.dev)
        D = torch.load(part, map_location=self.dev) if os.path.exists(part) else {"K": [], "R": [], "info": []}
        rows = list(corr.itertuples())
        for i in range(len(D["K"]), len(rows)):
            r = rows[i]
            uq, ua = use.get(r.question, (None, None))
            k, d, nll, steps, nctx = self.compute_delta_use(r.question, r.correct_answer, uq, ua, layer)
            D["K"].append(k)
            D["R"].append(d)
            D["info"].append((nll, steps, nctx))
            if i % 10 == 9 or i == len(rows) - 1:
                torch.save(D, part)
                print(f"  {tag} L{layer} delta {i + 1}/{len(rows)}  last nll {nll:.3f}  contexts {nctx}", flush=True)
        out = {"K": torch.stack(D["K"]), "R": torch.stack(D["R"]), "info": D["info"]}
        torch.save(out, path)
        os.remove(part)
        return out


def use_map():
    u = pd.read_csv(SETS["use"])
    return {r.source_question: (r.question, r.expected_answer.split("|")[0]) for r in u.itertuples()}


def test():
    os.makedirs(OUT, exist_ok=True)
    E = UseEditor(se.load_spans("data/subjects_trivia_v2.csv"))
    corr = we.corrections_with_canonical("runs/gemma3-4b-phase4/corrections.csv")
    for split in SETS:  # phase 12's unedited baselines of this exact pipeline; the use set gets its own
        dst = os.path.join(OUT, f"{split}_off.csv")
        if split != "use" and not os.path.exists(dst):
            shutil.copy(os.path.join(P12, f"{split}_off.csv"), dst)
    E.reset()
    if not os.path.exists(os.path.join(OUT, "use_off.csv")):
        E.run_set(SETS["use"], os.path.join(OUT, "use_off.csv"))
    use = use_map()
    D = E.deltas_use(corr, use, LAYER, f"{TAG}_test")
    info = pd.DataFrame(D["info"], columns=["nll", "steps", "contexts"])
    info.insert(0, "question", corr["question"].values)
    info.to_csv(os.path.join(OUT, "delta_info.csv"), index=False)
    print(f"facts trained on two contexts: {(info['contexts'] == 2).sum()} / {len(info)}", flush=True)
    E.apply(LAYER, D, LAM)
    for split, qfile in SETS.items():
        out = os.path.join(OUT, f"{split}_use.csv")
        if not os.path.exists(out):
            E.run_set(qfile, out)
    E.reset()
    if not os.path.exists(os.path.join(OUT, "use_p12edit.csv")):  # phase 12's edit on the use set, for reference
        D12 = E.deltas(corr, LAYER, f"{se.TAG}_test_edited")
        E.apply(LAYER, D12, LAM)
        E.run_set(SETS["use"], os.path.join(OUT, "use_p12edit.csv"))
        E.reset()


def analyze():
    from analyze_phase12 import fixed_broke, load, pct
    from grader import grade
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    corr = pd.read_csv("runs/gemma3-4b-phase4/corrections.csv")
    edited_q = list(corr["question"])
    info = pd.read_csv(os.path.join(OUT, "delta_info.csv")).set_index("question")
    two = set(info.index[info["contexts"] == 2])
    out("# Phase 23 — an edit trained for use (generated by phase23.py analyze)\n")
    out(f"Facts trained on two contexts (span found in U): {len(two)} / {len(info)}; the rest keep phase 12's training.\n")
    out("| split | arm | acc off | acc on | fixed | broke |")
    out("|---|---|---|---|---|---|")
    res = {}
    for split in ("train", "paraphrase", "holdout", "direct"):
        off = load(OUT, split, "off")
        for arm, d, a in (("use", OUT, "use"), ("phase 12", P12, "edited"), ("phase 12 placebo", P12, "placebo")):
            r = res[split, arm] = fixed_broke(off, load(d, split, a))
            out(f"| {split} | {arm} | {r['acc_off']:.1%} | {r['acc_on']:.1%} | {r['fixed']} / {r['wrong_off']} | {r['broke']} / {r['right_off']} |")
    out("")
    uoff = load(OUT, "use", "off")
    uu = load(OUT, "use", "use")
    p12u = os.path.join(OUT, "use_p12edit.csv")
    up = pd.read_csv(p12u).drop_duplicates("question").set_index("question") if os.path.exists(p12u) else None
    uset = pd.read_csv(SETS["use"])
    q2 = [r.question for r in uset.itertuples() if r.source_question in two]
    q1 = [r.question for r in uset.itertuples() if r.source_question not in two]
    for name, qs in (("span in U (trained on U)", q2), ("span not in U (not trained on U)", q1)):
        on = int(uu.loc[qs, "correct"].sum())
        out(f"Training use questions, {name}: off {int(uoff.loc[qs, 'correct'].sum())} / {len(qs)}, use edit {on} / {len(qs)}"
            + (f", phase 12 edit {int(up.loc[qs, 'correct'].sum())} / {len(qs)}" if up is not None else ""))
    out("")
    items = pd.read_csv("data/questions_twohop.csv")
    items["direct_question"] = pd.read_csv("data/questions_twohop_direct.csv")["question"].values
    w = {"off": load(OUT, "twohop", "off"), "use": load(OUT, "twohop", "use"), "p12": load(P12, "twohop", "edited"),
         "placebo": load(P12, "twohop", "placebo")}
    wd = load(OUT, "direct", "off")
    tw = [r.question for r in items.itertuples() if wd.loc[r.direct_question, "correct"] == 1 and w["off"].loc[r.question, "correct"] == 0]
    k = {a: int(sum(w[a].loc[x, "correct"] for x in tw)) for a in ("use", "p12", "placebo")}
    srcs = dict(zip(items["question"], items["source_question"]))
    k2 = int(sum(w["use"].loc[x, "correct"] for x in tw if srcs[x] in two))
    n2 = sum(1 for x in tw if srcs[x] in two)
    out(f"Two-hop targets (direct right, two-hop wrong, memory off): use edit {pct(k['use'], len(tw))}, phase 12 edit "
        f"{pct(k['p12'], len(tw))}, placebo {pct(k['placebo'], len(tw))}. Of these, facts trained on two contexts: {k2} / {n2}.")
    bridge = dict(zip(items["question"], items["bridge_aliases"]))
    for a in ("off", "use", "p12"):
        m = sum(grade(x, str(w[a].loc[x, "answer"]), bridge[x])[0] for x in items["question"])
        out(f"  Two-hop answers naming the bridge entity, {a}: {m} / {len(items)}")
    t = fixed_broke(load(OUT, "train", "off"), load(OUT, "train", "use"), edited_q)
    t12 = fixed_broke(load(OUT, "train", "off"), load(P12, "train", "edited"), edited_q)
    out(f"\nEdited questions: use edit fixes {pct(t['fixed'], t['wrong_off'])} (phase 12: {pct(t12['fixed'], t12['wrong_off'])}).\n")
    out("## Predictions\n")
    on2 = int(uu.loc[q2, "correct"].sum())
    out(f"**P1 (>= 60% of the training use questions with the span in U are right after the edit):** {pct(on2, len(q2))} -> "
        f"{'holds' if len(q2) and on2 / len(q2) >= 0.6 else 'fails'}")
    out(f"**P2 (>= 10 / 43 two-hop targets fixed):** {k['use']} / {len(tw)} -> {'holds' if k['use'] >= 10 else 'fails'}")
    tr = res["train", "use"]["fixed"]
    out(f"**P3 (train questions fixed >= 86):** {tr} -> {'holds' if tr >= 86 else 'fails'}")
    hb = res["holdout", "use"]["broke"]
    out(f"**P4 (held-out broken <= 16):** {hb} -> {'holds' if hb <= 16 else 'fails'}")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"test": test, "analyze": analyze}[sys.argv[1]]()
