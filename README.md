# reflective_ai
An LLM system that learns from its mistakes without fine-tuning: it writes itself a lesson after each wrong answer, stores it in FAISS, and retrieves relevant lessons on new questions. A controlled eval with a held-out set showed the lessons can improve *how* the model reasons but can't fix *what it knows*, and when its recall is wrong they sometimes make answers worse.

Start with [WRITEUP.md](WRITEUP.md) (the whole project in one read). [SUMMARY.md](SUMMARY.md) has the per-phase claims, [RESULTS.md](RESULTS.md) the full tables and pre-registrations, and [NOTES.md](NOTES.md) the working log.
