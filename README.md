# reflective_ai

Can a small, frozen language model learn from corrections to its own mistakes? 67 small experiments on Gemma 3 4B, run on one 8 GB laptop GPU, with predictions written down before each run from phase 4 on.

- **What works:** a memory of corrected facts behind a fixed similarity gate. It answers corrected questions and their paraphrases and leaves unrelated answers alone.
- **What doesn't:** self-written lessons (they break more answers than they fix) and writing the facts into the weights.
- **The catch:** the memory is an attack surface. One planted record flips 93% of the answers the model knew, so every record has to be checked before it is stored.

## Read

| file | what it is |
|---|---|
| [WRITEUP.md](WRITEUP.md) | the whole project in one read; start here |
| [REPORT.md](REPORT.md) | the same as a paper-style report |
| [SUMMARY.md](SUMMARY.md) | every claim by topic, every failed prediction, a phase map |
| [RESULTS.md](RESULTS.md) | pre-registered designs, full tables, numbered findings |
| [NOTES.md](NOTES.md) | the working log |
| [EXTENSIONS.md](EXTENSIONS.md) | what could be done next, and a reading guide for writing the article |

## Use it

It was run on one laptop with an 8 GB NVIDIA GPU and 24 GB of RAM. The models take about 40 GB of disk. Checking 120 corrections took 26 minutes.

```
python local_system.py QUESTIONS.csv STORE OUT         # answer questions (columns question, expected_answer, category) with the memory
python local_system.py correct FEEDBACK.csv STORE      # check corrections (columns question, correct_answer), store the safe ones
python local_system.py approve STORE                   # after writing "yes" in the approve column of STORE/review.csv
python test_local_system.py                            # check the write policy without loading the large models
```

Answer first, then correct: a correction is stored at once only if its question is one the tool has already answered, word for word (the log is `STORE/asked.csv`). The log doesn't record who asked, so don't let the same untrusted person both ask and correct (RESULTS.md, finding 139).

## Layout

| path | what is in it |
|---|---|
| `*.py` | the code: one script per phase (`phaseNN.py`), builders (`build_*.py`), the final pipeline (`local_system.py`), shared modules (`agent.py`, `memory.py`, `grader.py`, `llm_client.py`) |
| `data/` | question sets, rewordings and subjects |
| `runs/` | each phase's outputs; `runs/phase1/` holds phase 1's results |
| `chains/` | PowerShell scripts that ran the long phases step by step |
| `archive/` | local leftovers, not committed |

RESULTS.md and NOTES.md are logs, so before 2026-12-11 they name question files and chain scripts without `data/` and `chains/`.

Run scripts from the repository root, for example `python phase65.py analyze`. Building new question sets needs an NVIDIA API key in `.env`.
