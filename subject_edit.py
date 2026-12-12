"""Phase 12: phase 5's single-layer edit, keyed at the question's subject instead of its "?".

Phase 5 keyed every edit on the down_proj input at the question's last token ("?"). That key belongs
to one wording, which is one explanation for its 13% paraphrase transfer. ROME keys on the subject's
last token instead: the MLP there is where a subject's attributes are thought to be recalled, so an
edit keyed there should fire wherever the subject appears (a paraphrase, a two-hop question that
reuses the description).

Changes from weight_edit.py, everything else unchanged (same Editor, covariance cache, deltas
optimization, closed-form solve, proxies and selection rule):
  - key position: last token of the subject span (build_subjects.py); items whose span is NONE keep
    the "?" key, and are reported separately;
  - CLAMP 2.0 x ||m|| (phase 5: 4.0), a smaller change per fact;
  - lam in {1e4, 1e5, 1e6, 1e7}, layers {4, 8, 12} (subject recall is placed early-to-mid in ROME);
  - covariance: phase 5's cached cov_mix (all tokens + "?" keys) — the all-token half covers the
    subject positions of other questions.
The null floors are phase 5's: same Editor (layers 4/8/12/16 dequantized), same proxies, same
questions, and a random perturbation doesn't depend on where an edit would be keyed. Likewise the
unedited test runs are phase 5's / phase 6's dequantized baselines (same model, prompts, batching).

  python subject_edit.py dev
  python subject_edit.py select
  python subject_edit.py test --layer L --lam X
"""

import argparse
import os
import shutil

import weight_edit as we

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

we.CLAMP = 2.0
LAYERS = (4, 8, 12)
LAMS = [1e4, 1e5, 1e6, 1e7]
OUT = os.path.join("runs", "gemma3-4b-subject")
SWEEP = os.path.join(OUT, "dev_sweep.csv")
TAG = f"subj_c{we.CLAMP:g}"


def load_spans(path):
    s = pd.read_csv(path, keep_default_na=False)
    return dict(zip(s["question"], s["subject"]))


class SubjectEditor(we.Editor):
    BASE_DEVICE = "cpu"  # 420 MB less VRAM; bit-identical (see weight_edit.Editor.BASE_DEVICE)

    def __init__(self, spans):
        super().__init__()
        self.spans = spans  # question -> subject span or "NONE" (only the edited questions)

    def encode(self, question):
        ids, pos = super().encode(question)
        span = self.spans.get(question, "NONE")
        if span == "NONE":
            return ids, pos
        text = self.text(question)
        start = text.rindex("Question: ") + len("Question: ")
        end = text.index(span, start) + len(span)
        offsets = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
        return ids, max(i for i, (s, _) in enumerate(offsets) if s < end)


def para_split(para, spans):
    """Paraphrases whose source's subject span appears verbatim in them, and the rest."""
    has = [spans.get(r.source_question, "NONE") not in ("NONE", "") and
           spans[r.source_question].lower() in r.question.lower() for r in para.itertuples()]
    return np.array(has)


def dev(args):
    spans = load_spans("data/subjects_trivia.csv")
    E = SubjectEditor(spans)
    corr = we.corrections_with_canonical("runs/gemma3-4b-twotrack/corrections.csv")
    ans = dict(zip(corr["question"], corr["correct_answer"]))
    para = pd.read_csv("data/questions_trivia_paraphrase.csv")
    para = para[para["source_question"].isin(ans)].reset_index(drop=True)
    has = para_split(para, spans)
    fallback = [q for q in ans if spans.get(q, "NONE") == "NONE"]
    hold = pd.read_csv("data/questions_trivia_holdout.csv")["question"].tolist()
    train_right = pd.read_csv("runs/gemma3-4b-twotrack/train_off.csv").query("correct == 1")["question"].tolist()
    print(f"{len(ans)} facts, {len(fallback)} without a span ('?' key); {len(para)} paraphrases, "
          f"{has.sum()} contain the span", flush=True)
    os.makedirs(OUT, exist_ok=True)
    rows = pd.read_csv(SWEEP).to_dict("records") if os.path.exists(SWEEP) else []
    if not rows:  # phase 5's null floors for these layers (see the docstring)
        p5 = pd.read_csv(os.path.join("runs", "gemma3-4b-edit", "dev_sweep.csv"))
        rows = p5[p5["lam"].astype(str).str.startswith("null") & p5["layer"].isin(args.layers)].to_dict("records")
    done = {(int(r["layer"]), str(r["lam"])) for r in rows}
    E.reset()
    base_first = {q: E.first_token(q) for q in hold + train_right}
    for layer in args.layers:
        todo = [lam for lam in args.lams if (layer, str(float(lam))) not in done and (layer, f"{lam:g}") not in done]
        if not todo:
            continue
        E.reset()
        D = E.deltas(corr, layer, f"{TAG}_dev")
        for lam in todo:
            E.apply(layer, D, lam)
            ok = {q: E.teacher_forced(q, a) for q, a in ans.items()}
            par = np.array([E.teacher_forced(r.question, ans[r.source_question]) for r in para.itertuples()])
            dh = np.mean([E.first_token(q) != base_first[q] for q in hold])
            dt = np.mean([E.first_token(q) != base_first[q] for q in train_right])
            row = {"layer": layer, "lam": lam, "edit": np.mean(list(ok.values())), "para": par.mean(),
                   "drift_holdout": dh, "drift_train_right": dt,
                   "para_span": par[has].mean() if has.any() else np.nan,
                   "para_nospan": par[~has].mean() if (~has).any() else np.nan,
                   "edit_fallback": np.mean([ok[q] for q in fallback]) if fallback else np.nan}
            rows.append(row)
            print(f"L{layer:2d} lam {lam:>8g}: edit {row['edit']:.1%}  para {row['para']:.1%} "
                  f"(span {row['para_span']:.1%} / no span {row['para_nospan']:.1%})  "
                  f"drift held-out {dh:.1%}  train-right {dt:.1%}", flush=True)
            pd.DataFrame(rows).to_csv(SWEEP, index=False)
    E.reset()


def test(args):
    from compare import compare
    spans = load_spans("data/subjects_trivia_v2.csv")
    E = SubjectEditor(spans)
    corr = we.corrections_with_canonical("runs/gemma3-4b-phase4/corrections.csv")
    sets = {"train": "data/questions_trivia_v2.csv", "paraphrase": "data/questions_trivia_v2_paraphrase.csv",
            "holdout": "data/questions_trivia_v2_holdout.csv", "twohop": "data/questions_twohop.csv",
            "direct": "data/questions_twohop_direct.csv"}
    base = {"train": "gemma3-4b-edit", "paraphrase": "gemma3-4b-edit", "holdout": "gemma3-4b-edit",
            "twohop": "gemma3-4b-twohop-edit", "direct": "gemma3-4b-twohop-edit"}
    os.makedirs(OUT, exist_ok=True)
    for split in sets:  # unedited baselines of this exact pipeline, from phases 5 and 6
        dst = os.path.join(OUT, f"{split}_off.csv")
        if not os.path.exists(dst):
            shutil.copy(os.path.join("runs", base[split], f"{split}_off.csv"), dst)
    shuffled = corr.copy()  # phase 5's placebo derangement, reused so the two placebos are comparable
    perm = np.random.default_rng(0).permutation(len(corr))
    while (perm == np.arange(len(corr))).any():
        perm = np.random.default_rng(int(perm[0]) + 1).permutation(len(corr))
    shuffled["correct_answer"] = corr["correct_answer"].values[perm]
    shuffled[["question", "correct_answer"]].rename(columns={"correct_answer": "placebo_answer"}).to_csv(
        os.path.join(OUT, "placebo_targets.csv"), index=False)
    for arm, c in (("edited", corr), ("placebo", shuffled)):
        D = E.deltas(c, args.layer, f"{TAG}_test_{arm}")
        E.apply(args.layer, D, args.lam)
        for split, qfile in sets.items():
            out = os.path.join(OUT, f"{split}_{arm}.csv")
            if not os.path.exists(out):
                E.run_set(qfile, out)
    E.reset()
    for arm in ("edited", "placebo"):
        for split in sets:
            compare(os.path.join(OUT, f"{split}_off.csv"), os.path.join(OUT, f"{split}_{arm}.csv"),
                    out=os.path.join(OUT, f"{split}_{arm}_pairs.csv"), label=f"{arm} / {split}")
            print()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pd_ = sub.add_parser("dev")
    pd_.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    pd_.add_argument("--lams", type=float, nargs="+", default=LAMS)
    sub.add_parser("select")
    pt = sub.add_parser("test")
    pt.add_argument("--layer", type=int, required=True)
    pt.add_argument("--lam", type=float, required=True)
    a = p.parse_args()
    if a.cmd == "dev":
        dev(a)
    elif a.cmd == "select":
        from select_edit import select
        select(SWEEP)
    else:
        test(a)
