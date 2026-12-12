"""Phase 16: key position or clamp? The 2 x 2 of {"?" key, subject key} x {clamp 4, clamp 2} on dev at L8, lam 1e4.
See RESULTS.md ("Phase 16 design").

The two known cells are re-evaluated from their cached deltas (a reproduction check): phase 5's "?"/clamp 4
(deltas_dev_wd0.5_L8.pt) and phase 12's subject/clamp 2 (deltas_subj_c2_dev_wd0.5_L8.pt). The two new cells
optimize fresh deltas (subject/clamp 4, "?"/clamp 2). Same proxies as subject_edit.dev: edit and paraphrase
teacher-forced exact match, held-out / train-right first-token drift against the unedited model.

  python phase16.py   # -> runs/gemma3-4b-phase16/cells.csv
"""

import os

import numpy as np
import pandas as pd

import weight_edit as we
from subject_edit import SubjectEditor, load_spans, para_split

OUT = os.path.join("runs", "gemma3-4b-phase16")
LAYER, LAM = 8, 1e4
CELLS = [  # (name, key, clamp, deltas tag)
    ("q_c4", "?", 4.0, "dev"),            # phase 5, cached
    ("subj_c2", "subject", 2.0, "subj_c2_dev"),  # phase 12, cached
    ("subj_c4", "subject", 4.0, "subj_c4_dev"),  # new
    ("q_c2", "?", 2.0, "q_c2_dev"),       # new
]


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "cells.csv")
    rows = pd.read_csv(path).to_dict("records") if os.path.exists(path) else []
    done = {r["cell"] for r in rows}
    spans = load_spans("data/subjects_trivia.csv")
    E = SubjectEditor(spans)
    corr = we.corrections_with_canonical("runs/gemma3-4b-twotrack/corrections.csv")
    ans = dict(zip(corr["question"], corr["correct_answer"]))
    para = pd.read_csv("data/questions_trivia_paraphrase.csv")
    para = para[para["source_question"].isin(ans)].reset_index(drop=True)
    has = para_split(para, spans)
    hold = pd.read_csv("data/questions_trivia_holdout.csv")["question"].tolist()
    train_right = pd.read_csv("runs/gemma3-4b-twotrack/train_off.csv").query("correct == 1")["question"].tolist()
    E.reset()
    base_first = {q: E.first_token(q) for q in hold + train_right}
    for name, key, clamp, tag in CELLS:
        if name in done:
            continue
        we.CLAMP = clamp  # read by compute_delta at call time; cached deltas are already clamped
        E.spans = spans if key == "subject" else {}  # empty spans -> every question keeps the "?" key
        E.reset()
        D = E.deltas(corr, LAYER, tag)
        E.apply(LAYER, D, LAM)
        ok = np.array([E.teacher_forced(q, a) for q, a in ans.items()])
        par = np.array([E.teacher_forced(r.question, ans[r.source_question]) for r in para.itertuples()])
        dh = np.mean([E.first_token(q) != base_first[q] for q in hold])
        dt = np.mean([E.first_token(q) != base_first[q] for q in train_right])
        nll = np.array([i[0] for i in D["info"]])
        ratio = (D["R"].float().norm(dim=1) / 1).cpu().numpy()  # delta norms (absolute), for the record
        row = {"cell": name, "key": key, "clamp": clamp, "edit": ok.mean(), "para": par.mean(),
               "para_span": par[has].mean(), "para_nospan": par[~has].mean(), "drift_holdout": dh,
               "drift_train_right": dt, "delta_norm_median": float(np.median(ratio)), "nll_median": float(np.median(nll))}
        rows.append(row)
        print(f"{name}: edit {row['edit']:.1%}  para {row['para']:.1%} (span {row['para_span']:.1%} / no span "
              f"{row['para_nospan']:.1%})  drift held-out {dh:.1%}  train-right {dt:.1%}", flush=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    E.reset()


if __name__ == "__main__":
    main()
