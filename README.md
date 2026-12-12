# reflective_ai

Can a small, frozen language model learn from corrections to its own mistakes? 65 small experiments on Gemma 3 4B, run on one 8 GB laptop GPU, with predictions written down before each run from phase 4 on.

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

## Layout

| path | what is in it |
|---|---|
| `*.py` | the code: one script per phase (`phaseNN.py`), builders (`build_*.py`), the final pipeline (`local_system.py`), shared modules (`agent.py`, `memory.py`, `grader.py`, `llm_client.py`) |
| `data/` | question sets, rewordings and subjects |
| `runs/` | each phase's outputs; `runs/phase1/` holds phase 1's results |
| `chains/` | PowerShell scripts that ran the long phases step by step |
| `archive/` | local leftovers and old logs, not committed |

RESULTS.md and NOTES.md are logs, so before 2026-12-11 they name question files and chain scripts without `data/` and `chains/`.

Run scripts from the repository root, for example `python phase65.py analyze`. Building new question sets needs an NVIDIA API key in `.env`.
