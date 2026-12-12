"""Phase 12: the subject span of each corrected question, where subject_edit.py places its key.

ROME-style edits key on the subject's last token, so the edit should fire wherever the subject is
mentioned, not only at the "?" of one wording (phase 5's key). TriviaQA questions often have no single
named subject, so Nemotron is asked for the shortest span naming what the question is about (not the
answer), copied exactly. Rejected: not an exact substring of the question, contains an accepted answer,
or longer than 60 characters; after 3 tries (each told why the last was rejected) the item gets
subject NONE and subject_edit.py falls back to phase 5's "?" key for it.

  python build_subjects.py --corrections runs/gemma3-4b-twotrack/corrections.csv \\
      --train data/questions_trivia.csv --out data/subjects_trivia.csv          # dev (phase 3 split)
  python build_subjects.py                                            # test -> data/subjects_trivia_v2.csv
"""

import argparse
import os

os.environ["LLM_BACKEND"] = "api"

import pandas as pd  # noqa: E402

from build_paraphrases import PARAPHRASE_MODEL  # noqa: E402
from build_twohop import parse_json  # noqa: E402
from grader import grade  # noqa: E402
from llm_client import generate  # noqa: E402

PROMPT = """Here is a trivia question:

{question}

Its answer is: {answer}

Copy, exactly as written in the question, the shortest span that names the specific person, place, work, event or thing the question is about: the subject the question gives you, not the answer. Prefer a proper name if there is one. If the question names no specific subject, use "NONE".

Reply with ONLY a JSON object, no markdown: {{"subject": "..."}}{feedback}"""
MAX_TRIES = 3
MAX_LEN = 60


def check(span, question, aliases):
    if span == "NONE":
        return None
    if span not in question:
        return "it is not an exact substring of the question (copy it character for character)"
    if len(span) > MAX_LEN:
        return f"it is longer than {MAX_LEN} characters"
    if span.strip() == question.strip():
        return "it is the whole question"
    if grade(question, span, aliases)[0]:
        return "it contains the answer"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corrections", default="runs/gemma3-4b-phase4/corrections.csv")
    p.add_argument("--train", default="data/questions_trivia_v2.csv")
    p.add_argument("--out", default="data/subjects_trivia_v2.csv")
    p.add_argument("--model", default=PARAPHRASE_MODEL)
    args = p.parse_args()
    corr = pd.read_csv(args.corrections)
    tr = pd.read_csv(args.train)
    aliases = dict(zip(tr["question"], tr["expected_answer"]))
    part = args.out + ".partial"  # one row per finished question, so a stopped build resumes
    done = pd.read_csv(part, keep_default_na=False) if os.path.exists(part) else pd.DataFrame(columns=["question", "subject", "tries"])
    rows = done.to_dict("records")
    seen = set(done["question"])
    for i, r in enumerate(corr.itertuples()):
        if r.question in seen:
            continue
        feedback, span, tries = "", "NONE", 0
        for tries in range(1, MAX_TRIES + 1):
            item = parse_json(generate(PROMPT.format(question=r.question, answer=r.correct_answer, feedback=feedback),
                                       model=args.model), ("subject",))
            cand = (item or {}).get("subject", "").strip().strip('"') if item else ""
            reason = "no valid JSON" if not cand else check(cand, r.question, aliases[r.question])
            if reason is None:
                span = cand
                break
            feedback = f'\n\nYour previous reply "{cand}" was rejected because {reason}. Try again.'
        row = {"question": r.question, "subject": span, "tries": tries}
        pd.DataFrame([row]).to_csv(part, mode="a", header=not os.path.exists(part), index=False)
        rows.append(row)
        if i % 20 == 0:
            print(f"[{i}] {span!r}  <-  {r.question[:80]}", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(args.out, index=False)
    print(f"\n{len(out)} questions -> {args.out}; NONE (fallback to '?'): {(out['subject'] == 'NONE').sum()}")


if __name__ == "__main__":
    main()
