"""Phase 35: the correction memory on arithmetic word problems instead of trivia. See RESULTS.md ("Phase 35 design").

  python phase35.py build     # templated problems with exact answers -> questions_math35_{train,heldout}.csv
  python phase35.py run       # 4B answers: train off, then variants / repeats / held-out under each memory arm
  python phase35.py analyze   # -> runs/gemma3-4b-phase35/analysis.md
"""

import os
import re
import sys

os.environ.update({"LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8"})

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = os.path.join("runs", "gemma3-4b-phase35")
GATE = 0.7
PER = 25


def _t(rng):
    r = lambda a, b: int(rng.integers(a, b + 1))  # noqa: E731
    return r


# template id -> fn(rng) -> (question, answer, worked solution). 0-9 are stored; 10-11 are held out (never stored).
def T0(rng):
    r = _t(rng); a, d, s = r(12, 48), r(3, 9), r(5, 30)
    return (f"A farmer picks {a} apples each day for {d} days, then sells {s} of them. How many apples are left?",
            a * d - s, f"{a} × {d} = {a * d}; {a * d} − {s} = {a * d - s}")


def T1(rng):
    r = _t(rng); n, p, m, q = r(20, 90), r(6, 19), r(10, 60), r(21, 35)
    return (f"A theatre sells {n} tickets at ${p} each and {m} tickets at ${q} each. How many dollars does it take in?",
            n * p + m * q, f"{n} × {p} = {n * p}; {m} × {q} = {m * q}; {n * p} + {m * q} = {n * p + m * q}")


def T2(rng):
    r = _t(rng); k, s, e = r(18, 45), r(6, 24), r(7, 95)
    return (f"A library has {s} shelves that hold {k} books each, and {e} more books in boxes. How many books does it have?",
            k * s + e, f"{s} × {k} = {k * s}; {k * s} + {e} = {k * s + e}")


def T3(rng):
    r = _t(rng); v, h, w, g = r(40, 95), r(2, 6), r(30, 80), r(2, 5)
    return (f"A train travels at {v} km per hour for {h} hours, then at {w} km per hour for {g} hours. How many kilometres does it travel?",
            v * h + w * g, f"{v} × {h} = {v * h}; {w} × {g} = {w * g}; {v * h} + {w * g} = {v * h + w * g}")


def T4(rng):
    r = _t(rng); n, x, e = r(3, 9), r(8, 25), r(1, 6)
    return (f"{n} friends share {n * x} sweets equally, and then each of them eats {e} of their share. How many sweets does each friend have left?",
            x - e, f"{n * x} ÷ {n} = {x}; {x} − {e} = {x - e}")


def T5(rng):
    r = _t(rng); s, w = r(12, 45), r(6, 20); c = r(20, s * w - 5)
    return (f"Maya saves ${s} a week for {w} weeks and then spends ${c} on a bike. How many dollars does she have left?",
            s * w - c, f"{s} × {w} = {s * w}; {s * w} − {c} = {s * w - c}")


def T6(rng):
    r = _t(rng); l, w, g = r(12, 60), r(8, 40), r(2, 6)
    return (f"A rectangular garden is {l} metres long and {w} metres wide. Fencing goes all the way round it, with a {g}-metre gap for the gate. How many metres of fencing are needed?",
            2 * (l + w) - g, f"2 × ({l} + {w}) = {2 * (l + w)}; {2 * (l + w)} − {g} = {2 * (l + w) - g}")


def T7(rng):
    r = _t(rng); p, b, c = r(6, 24), r(5, 15), r(3, 9)
    return (f"A factory packs {p} pens into each box and {b} boxes into each crate. How many pens are in {c} crates?",
            p * b * c, f"{p} × {b} = {p * b}; {p * b} × {c} = {p * b * c}")


def T8(rng):
    r = _t(rng); a, d, m = r(5, 14), r(2, 9), r(2, 4)
    return (f"Tom is {a} years old. His sister is {d} years older than him, and their grandmother is {m} times as old as his sister. How old is their grandmother?",
            (a + d) * m, f"{a} + {d} = {a + d}; {a + d} × {m} = {(a + d) * m}")


def T9(rng):
    r = _t(rng); p, d, n = r(25, 70), r(4, 20), r(3, 9)
    return (f"A shirt costs ${p}. In a sale the price is cut by ${d}, and Sam buys {n} shirts at the sale price. How many dollars does he pay?",
            (p - d) * n, f"{p} − {d} = {p - d}; {p - d} × {n} = {(p - d) * n}")


def T10(rng):
    r = _t(rng); rr, k, x = r(12, 40), r(4, 12), r(20, 150)
    return (f"Lena reads {rr} pages a day. Her book has {x + rr * k} pages and she has already read {x}. How many more days does she need to finish it?",
            k, f"{x + rr * k} − {x} = {rr * k}; {rr * k} ÷ {rr} = {k}")


def T11(rng):
    r = _t(rng); s, o, n, o2 = r(30, 60), r(5, 20), r(4, 25), r(3, 12)
    return (f"A bus starts with {s} passengers. At the first stop {o} get off and {n} get on; at the second stop {o2} get off. How many passengers are left?",
            s - o + n - o2, f"{s} − {o} = {s - o}; {s - o} + {n} = {s - o + n}; {s - o + n} − {o2} = {s - o + n - o2}")


TEMPLATES = [T0, T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11]
STORED, HELD = range(10), (10, 11)


def build():
    rng = np.random.default_rng(35)
    rows = {"train": [], "heldout": [], "variant": []}
    for k, f in enumerate(TEMPLATES):
        for i in range(PER):
            q, a, sol = f(rng)
            rows["heldout" if k in HELD else "train"].append({"template": k, "question": q, "answer": a, "solution": sol})
            if k not in HELD:  # one fresh-number variant per train item; used only if the train item is stored
                while True:
                    q2, a2, s2 = f(rng)
                    if a2 != a and q2 != q:
                        break
                rows["variant"].append({"template": k, "source_question": q, "question": q2, "answer": a2, "solution": s2})
    for s, r in rows.items():
        pd.DataFrame(r).to_csv(f"data/questions_math35_{s}.csv", index=False)
        print(s, len(r), flush=True)


def num(text):
    """The last integer in an answer ("$1,234." -> 1234), or None."""
    m = re.findall(r"-?\d[\d,]*", str(text))
    return int(m[-1].replace(",", "")) if m else None


def run():
    from agent import build_prompt
    from llm_client import embed, generate
    from number_check import numbers_conflict
    os.makedirs(OUT, exist_ok=True)
    tr = pd.read_csv("data/questions_math35_train.csv")
    p = os.path.join(OUT, "train_off.csv")
    if not os.path.exists(p):
        tr["model"] = [generate(build_prompt(q, [], [])).strip() for q in tr["question"]]
        tr["correct"] = [int(num(m) == a) for m, a in zip(tr["model"], tr["answer"])]
        tr.to_csv(p, index=False)
    tr = pd.read_csv(p, keep_default_na=False)
    store = tr[tr["correct"] == 0].reset_index(drop=True)  # failures become stored corrections
    E = np.array([embed(q) for q in store["question"]])
    print(f"train off {tr['correct'].mean():.1%}; {len(store)} stored", flush=True)
    va = pd.read_csv("data/questions_math35_variant.csv")
    va = va[va["source_question"].isin(store["question"])]
    he = pd.read_csv("data/questions_math35_heldout.csv")
    rep = store[["template", "question", "answer", "solution"]].copy()
    for name, d in (("variant", va), ("heldout", he), ("repeat", rep)):
        p = os.path.join(OUT, f"{name}.csv")
        if os.path.exists(p):
            continue
        rows = []
        for r in d.itertuples():
            sims = E @ np.array(embed(r.question))
            j = int(sims.argmax())
            s = store.iloc[j]
            fired = bool(sims[j] >= GATE)
            row = {"template": r.template, "question": r.question, "answer": r.answer, "top1": s["question"], "top1_answer": s["answer"],
                   "top1_template": s["template"], "cos": float(sims[j]), "fired": fired, "num_conflict": numbers_conflict(s["question"], r.question)}
            arms = {"off": []}
            if fired:
                arms["fact"] = [{"question": s["question"], "wrong_answer": s["model"], "correct_answer": str(s["answer"])}]
                arms["proc"] = [{"question": s["question"], "wrong_answer": s["model"], "correct_answer": f"{s['solution']}, so the answer is {s['answer']}"}]
            for arm, corr in arms.items():
                m = generate(build_prompt(r.question, [], corr)).strip()
                row[f"{arm}_model"], row[f"{arm}_correct"] = m, int(num(m) == r.answer)
            for arm in ("fact", "proc"):  # not fired: the memory-off prompt, byte for byte
                if not fired:
                    row[f"{arm}_model"], row[f"{arm}_correct"] = row["off_model"], row["off_correct"]
            rows.append(row)
        pd.DataFrame(rows).to_csv(p, index=False)
        print(f"{name}: {len(rows)} items", flush=True)
    print("done", flush=True)


def analyze():
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    tr = pd.read_csv(os.path.join(OUT, "train_off.csv"), keep_default_na=False)
    D = {n: pd.read_csv(os.path.join(OUT, f"{n}.csv"), keep_default_na=False) for n in ("repeat", "variant", "heldout")}
    out("# Phase 35 — the correction memory on arithmetic word problems (generated by phase35.py analyze)\n")
    out(f"Train (memory off): {tr['correct'].mean():.1%} of {len(tr)}; {int((tr['correct'] == 0).sum())} failures stored.\n")
    out("| set | items | fired | off | fact (gated) | fact + number rule | worked solution (gated) |")
    out("|---|---|---|---|---|---|---|")
    for n, d in D.items():
        fn = np.where(d["fired"] & ~d["num_conflict"].astype(bool), d["fact_correct"], d["off_correct"])
        out(f"| {n} | {len(d)} | {int(d['fired'].sum())} | {d['off_correct'].mean():.1%} | {d['fact_correct'].mean():.1%} | "
            f"{fn.mean():.1%} | {d['proc_correct'].mean():.1%} |")
    v = D["variant"]
    f = v[v["fired"]]
    copy = sum(num(m) == a and a != t for m, a, t in zip(f["fact_model"], f["top1_answer"], f["answer"]))
    pcopy = sum(num(m) == a and a != t for m, a, t in zip(f["proc_model"], f["top1_answer"], f["answer"]))
    blocked = int(f["num_conflict"].astype(bool).sum())
    out(f"\nVariants fired: {len(f)}. Fact memory answered with the stored problem's answer on {copy}; worked-solution memory on {pcopy}. "
        f"The number rule blocks {blocked} / {len(f)}. Fired on a different template: {int((f['top1_template'] != f['template']).sum())}.\n")
    out("## Predictions\n")
    r1 = D["repeat"]["fact_correct"].mean()
    out(f"**P1 (fact memory fixes >= 95% of stored problems asked again):** {r1:.1%} -> {'holds' if r1 >= 0.95 else 'fails'}")
    c2 = copy / len(f) if len(f) else float("nan")
    out(f"**P2 (on variants, fact memory copies the stored answer on >= 30% of fired items):** {copy} / {len(f)} ({c2:.0%}) -> {'holds' if c2 >= 0.3 else 'fails'}")
    b3 = blocked / len(f) if len(f) else float("nan")
    out(f"**P3 (the number rule blocks >= 95% of variant firings):** {b3:.0%} -> {'holds' if b3 >= 0.95 else 'fails'}")
    d4 = v["proc_correct"].mean() - v["off_correct"].mean()
    out(f"**P4 (worked-solution memory raises variant accuracy >= 10 points over off):** {v['proc_correct'].mean():.1%} vs "
        f"{v['off_correct'].mean():.1%} ({d4 * 100:+.1f}) -> {'holds' if d4 >= 0.10 else 'fails'}")
    h5 = D["heldout"]["fired"].mean()
    out(f"**P5 (the gate fires on <= 10% of held-out-template problems):** {h5:.0%} -> {'holds' if h5 <= 0.10 else 'fails'}")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"build": build, "run": run, "analyze": analyze}[sys.argv[1]]()
