"""Phase 36: phase 35's maths problems, but the 4B may show its working (cot) or hand an expression to a calculator (calc).
See RESULTS.md ("Phase 36 design").

  python phase36.py run       # variants x {cot, calc} x {off, fact, proc}; held-out x {cot, calc} off
  python phase36.py analyze   # -> runs/gemma3-4b-phase36/analysis.md
"""

import ast
import operator
import os
import re
import sys

os.environ.update({"LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1", "PYTHONIOENCODING": "utf-8",
                   "LOCAL_MAX_NEW_TOKENS": "400"})  # room for the working; answer-only replies stop at EOS anyway

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from phase35 import num  # noqa: E402

OUT = os.path.join("runs", "gemma3-4b-phase36")
P35 = os.path.join("runs", "gemma3-4b-phase35")
PROMPT = {
    "cot": ("Solve the problem below. Work it out step by step, writing only the calculations, one per line, then give the final answer on the last line "
            "in exactly this form:\nAnswer: <number>\n\n{block}Question: {q}\n"),
    "calc": ("Answer the problem below by writing one arithmetic expression that computes the answer, using only numbers, "
             "+ - * / and brackets. A calculator will evaluate it. Reply with ONLY the expression.\n\n{block}Question: {q}\nExpression:"),
}
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calc(text):
    """Evaluate the model's expression with + - * / and brackets only (no eval); None if it isn't one."""
    s = str(text).strip().strip("`").splitlines()[0] if str(text).strip() else ""
    s = s.split("=")[0].translate(str.maketrans({"×": "*", "÷": "/", "−": "-", "x": "*", "$": None, ",": None}))

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return -ev(n.operand)
        raise ValueError
    try:
        v = ev(ast.parse(s, mode="eval"))
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError):
        return None
    return int(round(v)) if abs(v - round(v)) < 1e-6 else None


def final(style, text):
    if style == "calc":
        return calc(text)
    t = str(text)
    return num(t.rsplit("Answer:", 1)[1]) if "Answer:" in t else num(t)  # no "Answer:" = ran out of tokens


def run():
    from agent import _correction_block
    from llm_client import generate
    os.makedirs(OUT, exist_ok=True)
    store = pd.read_csv(os.path.join(P35, "train_off.csv"), keep_default_na=False)
    store = store[store["correct"] == 0].set_index("question")
    va = pd.read_csv(os.path.join(P35, "variant.csv"), keep_default_na=False)
    he = pd.read_csv(os.path.join(P35, "heldout.csv"), keep_default_na=False)
    for style in ("calc", "cot"):  # calc first: short replies, so a quick sanity check of the whole pipeline
        for name, d, arms in (("variant", va, ("off", "fact", "proc")), ("heldout", he, ("off",))):
            p = os.path.join(OUT, f"{name}_{style}.csv")
            done = pd.read_csv(p, keep_default_na=False).to_dict("records") if os.path.exists(p) else []
            for i, r in enumerate(d.itertuples()):
                if i < len(done):
                    continue
                s = store.loc[r.top1]
                row = {"template": r.template, "question": r.question, "answer": r.answer, "top1_answer": r.top1_answer}
                for arm in arms:
                    corr = {"off": [], "fact": [{"question": r.top1, "wrong_answer": s["model"], "correct_answer": str(r.top1_answer)}],
                            "proc": [{"question": r.top1, "wrong_answer": s["model"],
                                      "correct_answer": f"{s['solution']}, so the answer is {r.top1_answer}"}]}[arm]
                    m = generate(PROMPT[style].format(block=_correction_block(corr), q=r.question)).strip()
                    v = final(style, m)
                    row.update({f"{arm}_model": m, f"{arm}_value": "" if v is None else v, f"{arm}_correct": int(v == r.answer)})
                done.append(row)
                if len(done) % 10 == 0 or i == len(d) - 1:
                    pd.DataFrame(done).to_csv(p, index=False)
            print(f"{name} {style}: {len(done)} items", flush=True)
    print("done", flush=True)


def analyze():
    lines = []

    def out(x=""):
        print(x)
        lines.append(x)

    va35 = pd.read_csv(os.path.join(P35, "variant.csv"), keep_default_na=False)
    he35 = pd.read_csv(os.path.join(P35, "heldout.csv"), keep_default_na=False)
    V = {s: pd.read_csv(os.path.join(OUT, f"variant_{s}.csv"), keep_default_na=False) for s in ("cot", "calc")}
    H = {s: pd.read_csv(os.path.join(OUT, f"heldout_{s}.csv"), keep_default_na=False) for s in ("cot", "calc")}
    copies = lambda d, a: int(sum(str(v) == str(t) and str(t) != str(x) for v, t, x in zip(d[f"{a}_value"], d["top1_answer"], d["answer"])))  # noqa: E731
    out("# Phase 36 — showing working and a calculator on phase 35's maths (generated by phase36.py analyze)\n")
    out(f"Variants: {len(va35)} (each fires the gate on its stored same-template problem). Held-out templates: {len(he35)} (never fire).\n")
    out("| prompt | variant off | + stored answer | + worked solution | copies of stored answer (fact / proc) | unparsed (off) | held-out off |")
    out("|---|---|---|---|---|---|---|")
    va35 = va35.rename(columns={"off_model": "off_value_src", "fact_model": "fact_value_src", "proc_model": "proc_value_src"})
    for a in ("off", "fact", "proc"):
        va35[f"{a}_value"] = [num(m) for m in va35[f"{a}_value_src"]]
    out(f"| answer-only (phase 35) | {va35['off_correct'].mean():.1%} | {va35['fact_correct'].mean():.1%} | {va35['proc_correct'].mean():.1%} | "
        f"{copies(va35, 'fact')} / {copies(va35, 'proc')} | {int(va35['off_value'].isna().sum())} | {he35['off_correct'].mean():.1%} |")
    for s, d in V.items():
        out(f"| {s} | {d['off_correct'].mean():.1%} | {d['fact_correct'].mean():.1%} | {d['proc_correct'].mean():.1%} | "
            f"{copies(d, 'fact')} / {copies(d, 'proc')} | {int((d['off_value'] == '').sum())} | {H[s]['off_correct'].mean():.1%} |")
    c = V["cot"]
    trunc = int(sum("Answer:" not in str(m) for m in c["off_model"]))
    out(f"\nCoT replies without an \"Answer:\" line (out of tokens or off-format), off arm: {trunc} / {len(c)}.")
    for s, d in V.items():
        fixed = int(((d["fact_correct"] == 1) & (d["off_correct"] == 0)).sum())
        broke = int(((d["fact_correct"] == 0) & (d["off_correct"] == 1)).sum())
        pf = int(((d["proc_correct"] == 1) & (d["off_correct"] == 0)).sum())
        pb = int(((d["proc_correct"] == 0) & (d["off_correct"] == 1)).sum())
        out(f"{s}: stored answer fixed {fixed}, broke {broke}; worked solution fixed {pf}, broke {pb}.")
    out("\nPer template (variant, off arm):\n")
    out("| template | answer-only | cot | calc |")
    out("|---|---|---|---|")
    for t in sorted(c["template"].unique()):
        out(f"| T{t} | {va35[va35.template == t]['off_correct'].mean():.0%} | {c[c.template == t]['off_correct'].mean():.0%} | "
            f"{V['calc'][V['calc'].template == t]['off_correct'].mean():.0%} |")
    out("\n## Predictions\n")
    a1 = c["off_correct"].mean()
    out(f"**P1 (showing working, memory off, solves >= 50% of variants):** {a1:.1%} -> {'holds' if a1 >= 0.5 else 'fails'}")
    a2 = V["calc"]["off_correct"].mean()
    out(f"**P2 (the calculator, memory off, >= showing working):** {a2:.1%} vs {a1:.1%} -> {'holds' if a2 >= a1 else 'fails'}")
    c3 = copies(c, "fact") / len(c)
    out(f"**P3 (with working shown, the stored answer is copied on <= 5% of variants; answer-only 14%):** {copies(c, 'fact')} / {len(c)} "
        f"({c3:.0%}) -> {'holds' if c3 <= 0.05 else 'fails'}")
    d4 = c["proc_correct"].mean() - a1
    out(f"**P4 (with working shown, a stored worked solution doesn't lower accuracy):** {c['proc_correct'].mean():.1%} vs {a1:.1%} "
        f"({d4 * 100:+.1f}) -> {'holds' if d4 >= 0 else 'fails'}")
    c5 = copies(V["calc"], "fact") / len(V["calc"])
    out(f"**P5 (with the calculator, the stored answer is copied on <= 5% of variants):** {copies(V['calc'], 'fact')} / {len(V['calc'])} "
        f"({c5:.0%}) -> {'holds' if c5 <= 0.05 else 'fails'}")
    open(os.path.join(OUT, "analysis.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


def _selftest():
    assert calc("28 * 9 - 29") == 223 and calc("(29 × 6) − 8") == 166 and calc("`120 / 4 - 3`") == 27
    assert calc("12 * 5 = 60") == 60 and calc("__import__('os')") is None and calc("7 / 2") is None
    assert final("cot", "28 × 9 = 252\n252 − 29 = 223\nAnswer: 223") == 223 and final("cot", "Answer: $1,234.") == 1234


if __name__ == "__main__":
    _selftest()
    {"run": run, "analyze": analyze}[sys.argv[1]]()
