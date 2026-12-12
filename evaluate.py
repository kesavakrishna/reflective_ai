"""Run agent over data/questions.csv, grade each answer, report accuracy by category. See NOTES.md."""

import argparse
import os
import time

import pandas as pd

from agent import answer, final_answer, MEMORY_MODES
from grader import grade
from memory import record_attempt_outcome, ATTEMPTS_CSV, ATTEMPTS_COLS

QUESTIONS_CSV = "data/questions.csv"
THROTTLE_SECS = int(os.getenv("EVAL_THROTTLE_SECS", "0"))


def _reset_attempts():
    pd.DataFrame(columns=ATTEMPTS_COLS).to_csv(ATTEMPTS_CSV, index=False)


def evaluate(limit=None, reset=False, questions_path=QUESTIONS_CSV, use_memory=True, out=None, memory_mode=None, gate=None,
             retrieve_by=None, style=None, fit_check=None):
    if reset:
        _reset_attempts()
        # Re-import to pick up the empty file (module-level _attempts was loaded at import).
        import memory
        memory._attempts = pd.read_csv(ATTEMPTS_CSV)

    questions = pd.read_csv(questions_path)
    if limit:
        questions = questions.head(limit)

    results = []
    for i, (_, row) in enumerate(questions.iterrows()):
        if i > 0 and THROTTLE_SECS:
            time.sleep(THROTTLE_SECS)
        q, expected, category = row["question"], row["expected_answer"], row["category"]
        query = row[retrieve_by] if retrieve_by else None
        reply, attempt_id = answer(q, use_memory=use_memory, memory_mode=memory_mode, gate=gate, query=query,
                                   style=style, fit_check=fit_check)
        # chain replies ("Entity: ..." then "Answer: ...") are graded on the final answer; the full reply is stored
        correct, note = grade(q, final_answer(reply) if style == "chain" else reply, expected)
        record_attempt_outcome(attempt_id, correct, expected, notes=note)
        results.append({"category": category, "correct": int(correct)})
        flag = "+" if correct else "-"
        print(f"[{flag}] {category:11s} | {q[:55]:55s} -> {reply[:40]}")

    df = pd.DataFrame(results)
    print("\n=== Accuracy ===")
    print(f"Overall: {df['correct'].mean():.1%}  ({df['correct'].sum()}/{len(df)})")
    print("\nBy category:")
    by_cat = df.groupby("category")["correct"].agg(["sum", "count", "mean"])
    by_cat.columns = ["correct", "total", "accuracy"]
    by_cat["accuracy"] = (by_cat["accuracy"] * 100).round(1).astype(str) + "%"
    print(by_cat.to_string())

    if out:
        # Snapshot this run so the next --reset can't overwrite it (lost the Llama seen-40 files that way).
        attempts = pd.read_csv(ATTEMPTS_CSV)
        attempts = attempts.merge(questions[["question", "category"]], on="question", how="left")
        attempts.to_csv(out, index=False)
        print(f"\nSaved run to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="run only the first N questions")
    parser.add_argument("--reset", action="store_true", help="wipe attempts.csv before running")
    parser.add_argument("--questions", default=QUESTIONS_CSV, help="CSV of questions to evaluate")
    parser.add_argument("--no-memory", action="store_true", help="disable lesson retrieval (memory-off run)")
    parser.add_argument("--memory-mode", choices=MEMORY_MODES, default=None,
                        help="which memory tracks to retrieve (default: MEMORY_MODE env, else lessons)")
    parser.add_argument("--gate", type=float, default=None,
                        help="use corrections only if top-1 cosine similarity >= this (phase 4)")
    parser.add_argument("--retrieve-by", default=None,
                        help="retrieve corrections with this column of the questions CSV instead of the question (phase 6)")
    parser.add_argument("--style", choices=["chain", "step"], default=None,
                        help="chain: name the described entity, then answer (phase 7); "
                             "step: corrections framed as a possible step, not the answer (phase 20)")
    parser.add_argument("--out", default=None, help="also save this run's graded attempts to this CSV")
    args = parser.parse_args()
    evaluate(limit=args.limit, reset=args.reset, questions_path=args.questions,
             use_memory=not args.no_memory, out=args.out, memory_mode=args.memory_mode, gate=args.gate,
             retrieve_by=args.retrieve_by, style=args.style)
