"""Phase 13: the self-check gate on a fresh split, run live. See RESULTS.md ("Phase 13 design").

  python run_phase13.py split    # fresh 250 / 250 TriviaQA split (seed 2), disjoint from phases 2-12
  python run_phase13.py gpu      # one model load: train off -> corrections -> every arm on every set, then scores
  python run_phase13.py analyze  # -> runs/gemma3-4b-phase13/analysis.md

`gpu` runs whatever is ready and skips finished outputs, so a stopped run resumes. With --wait it stays up
(model loaded) and polls for the API-built sets (paraphrases, two-hop, near-duplicates), so the model is
loaded once instead of once per set (Claude Code's memory reaper stopped jobs at model loads, phases 10-12).
"""

import os
import sys
import time

import pandas as pd

D = os.path.join("runs", "gemma3-4b-phase13")
GATE = 0.7
TRAIN, HOLDOUT = "data/questions_trivia_v3.csv", "data/questions_trivia_v3_holdout.csv"
SETS = {  # name -> (questions CSV, role in the analysis)
    "train": (TRAIN, "keep"),
    "holdout": (HOLDOUT, "other"),
    "paraphrase": ("data/questions_trivia_v3_paraphrase.csv", "keep"),
    "twohop": ("data/questions_twohop_v3.csv", "other"),
    "neardup": ("data/questions_neardup3.csv", "block"),
}
ARMS = {  # name -> evaluate() keyword arguments
    "off": {"use_memory": False},
    "gated": {"memory_mode": "corrections", "gate": GATE},
    "self": {"memory_mode": "corrections", "gate": GATE, "fit_check": "self"},
}
EXCLUDE = ["data/questions_trivia.csv", "data/questions_trivia_holdout.csv", "data/questions_trivia_v2.csv", "data/questions_trivia_v2_holdout.csv"]


def split():
    from huggingface_hub import hf_hub_download
    from build_triviaqa import build
    path = hf_hub_download("mandarjoshi/trivia_qa", "rc.nocontext/validation-00000-of-00001.parquet", repo_type="dataset")
    build(path, 250, 250, TRAIN, HOLDOUT, seed=2, exclude=EXCLUDE)
    new = set(pd.read_csv(TRAIN)["question"]) | set(pd.read_csv(HOLDOUT)["question"])
    old = set().union(*(set(pd.read_csv(f)["question"]) for f in EXCLUDE))
    print(f"{len(new)} new questions, overlap with phases 2-12: {len(new & old)}")


def gpu(wait=False):
    os.makedirs(D, exist_ok=True)
    os.environ.update({
        "LLM_BACKEND": "local", "HF_HUB_OFFLINE": "1",
        "ATTEMPTS_CSV": os.path.join(D, "attempts.csv"),
        "LESSONS_CSV": os.path.join(D, "lessons.csv"), "LESSONS_FAISS": os.path.join(D, "lessons.faiss"),
        "CORRECTIONS_CSV": os.path.join(D, "corrections.csv"), "CORRECTIONS_FAISS": os.path.join(D, "corrections.faiss"),
    })
    import agent
    import evaluate
    import fit_gate
    import memory
    from llm_client import load_local
    model, tok = load_local()

    # The self-check moved from fit_gate.py into fit_check.py: it must give phase 11's margins back.
    from fit_check import self_margin
    p11 = pd.read_csv(os.path.join("runs", "gemma3-4b-fitgate", "scores_twohop.csv")).query("fired").head(5)
    diffs = [abs(self_margin(model, tok, r.top1_question, r.top1_answer, r.question)[0] - r.self_margin) for r in p11.itertuples()]
    print(f"self-check vs phase 11 on 5 two-hop items: max |margin difference| {max(diffs):.4f}", flush=True)
    if max(diffs) > 0.05:
        raise SystemExit("the self-check no longer reproduces phase 11's margins")

    def run(name, arm):
        out = os.path.join(D, f"{name}_{arm}.csv")
        if os.path.exists(out):
            return
        print(f"\n##### {name} / {arm} #####", flush=True)
        agent.FIT_LOG.clear()
        evaluate.evaluate(reset=True, questions_path=SETS[name][0], out=out, **ARMS[arm])
        if arm == "self":
            pd.DataFrame(agent.FIT_LOG).to_csv(os.path.join(D, f"{name}_self_fit.csv"), index=False)

    run("train", "off")
    if memory._corrections.empty:  # memory.py creates an empty corrections.csv on import, so check rows
        print("\n##### corrections from the training failures #####", flush=True)
        train_off = pd.read_csv(os.path.join(D, "train_off.csv"))
        train_off.drop(columns=["category"], errors="ignore").to_csv(os.environ["ATTEMPTS_CSV"], index=False)
        import reflect
        reflect.reflect(reset=True, corrections_only=True)
    n_wrong = int((pd.read_csv(os.path.join(D, "train_off.csv"))["correct"] == 0).sum())
    if len(memory._corrections) != n_wrong:
        raise SystemExit(f"{len(memory._corrections)} corrections but {n_wrong} training failures; refusing to run the arms")

    # fit_gate.score() with this phase's sets: the same cosine / cross-encoder / self-check scoring as phase 11
    fit_gate.OUT = D
    fit_gate.SETS = {n: (q, D, None, None, role) for n, (q, role) in SETS.items()}
    while True:
        pending = []
        for name, (qfile, _role) in SETS.items():
            if not os.path.exists(qfile):
                pending.append(name)
                continue
            for arm in ARMS:
                run(name, arm)
        fit_gate.score()  # skips sets already scored or not built yet
        if not pending or not wait:
            break
        print(time.strftime("%H:%M"), f"waiting for {', '.join(pending)}", flush=True)
        time.sleep(300)
    print("gpu step done" if not pending else f"gpu step done except {pending}", flush=True)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "split":
        split()
    elif step == "gpu":
        gpu(wait="--wait" in sys.argv)
    elif step == "analyze":
        from analyze_phase13 import main
        main()
