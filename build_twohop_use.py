"""Phase 23: a second two-hop question per phase 4 correction, used only to train the edit (RESULTS.md, "Phase 23 design").

Same prompt and checks as build_twohop.py, plus: it must ask for a different fact than the test two-hop
question (data/questions_twohop.csv) for the same correction: its answer must not match the test question's answer,
and MiniLM cos to the test question must be < 0.9. Sources run 6 at a time; a stopped build resumes.

  python build_twohop_use.py     # -> data/questions_twohop_use.csv, data/questions_twohop_use_rejected.csv
"""

import os
import threading
from concurrent.futures import ThreadPoolExecutor

os.environ["LLM_BACKEND"] = "api"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from build_paraphrases import PARAPHRASE_MODEL  # noqa: E402
from build_twohop import HUNG, MAX_TRIES, PROMPT, check, parse  # noqa: E402
from grader import grade  # noqa: E402
from llm_client import embed, generate  # noqa: E402

OUT = "data/questions_twohop_use.csv"
MAX_COS = 0.9
AVOID = ('\n\nA different question already asks "{q}" (answer: {a}). Ask for a DIFFERENT fact about "{answer}", '
         "with a different answer.")
WORKERS = int(os.getenv("BUILD_WORKERS", "6"))
LOCK = threading.Lock()
COLS = ["source_question", "status", "question", "expected_answer", "bridge_answer", "bridge_aliases", "category"]


def cos(a, b):
    u, v = np.asarray(embed(a)), np.asarray(embed(b))
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def main():
    corr = pd.read_csv("runs/gemma3-4b-phase4/corrections.csv")
    tr = pd.read_csv("data/questions_trivia_v2.csv")
    aliases = dict(zip(tr["question"], tr["expected_answer"]))
    test = pd.read_csv("data/questions_twohop.csv").set_index("source_question")
    part = OUT + ".partial"
    done = pd.read_csv(part) if os.path.exists(part) else pd.DataFrame(columns=["source_question", "status"])
    seen = set(done["source_question"])

    def one(r):
        bridge = aliases[r.question]
        avoid = AVOID.format(q=test.loc[r.question, "question"], a=test.loc[r.question, "expected_answer"].split("|")[0],
                             answer=r.correct_answer) if r.question in test.index else ""
        reason, item = "no valid JSON", None
        for _ in range(MAX_TRIES):
            try:
                item = parse(generate(PROMPT.format(question=r.question, answer=r.correct_answer) + avoid, model=PARAPHRASE_MODEL))
            except HUNG:
                reason = "the generator timed out"
                break
            except Exception as e:  # noqa: BLE001 - rate limits after every retry: leave it for a re-run
                print(f"skipped ({type(e).__name__}): {r.question[:60]}", flush=True)
                return
            if item is None:
                continue
            reason = check(item, bridge)
            if reason is None and r.question in test.index:
                t = test.loc[r.question]
                if grade("", item["answer"], t["expected_answer"])[0]:
                    reason = "same answer as the test two-hop question"
                elif cos(item["two_hop"], t["question"]) >= MAX_COS:
                    reason = "too close to the test two-hop question"
            if reason is None:
                break
        row = {"source_question": r.question, "status": reason or "ok"}
        if reason is None:
            row.update({"question": item["two_hop"], "expected_answer": "|".join(dict.fromkeys([item["answer"], *item["aliases"]])),
                        "bridge_answer": r.correct_answer, "bridge_aliases": bridge, "category": "twohop_use"})
        with LOCK:
            pd.DataFrame([row]).reindex(columns=COLS).to_csv(part, mode="a", header=not os.path.exists(part), index=False)
            print(f"{'OK ' + row['question'][:90] if reason is None else 'REJECTED (' + reason + ')'}: {r.question[:50]}", flush=True)

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(one, [r for r in corr.itertuples() if r.question not in seen]))
    done = pd.read_csv(part)
    ok = done[done["status"] == "ok"]
    ok[["question", "expected_answer", "source_question", "bridge_answer", "bridge_aliases", "category"]].to_csv(OUT, index=False)
    done[done["status"] != "ok"][["source_question", "status"]].to_csv("data/questions_twohop_use_rejected.csv", index=False)
    print(f"\n{len(ok)} use questions from {len(corr)} corrections -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
