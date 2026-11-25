"""Gemma's own fit check on a retrieved correction (phase 11 "self"; phase 13 runs it inside the agent).

Asked whether the new question asks for the same thing as the stored one, so that the stored answer is also
its answer. It keeps the correction if logit("Yes") > logit("No") at the first reply token. Untuned.
"""

SELF_PROMPT = (
    "A quiz question you saw before, with its correct answer:\n"
    "Question: {stored_q}\nAnswer: {stored_a}\n\n"
    "A new question:\n{q}\n\n"
    "Does the new question ask for exactly the same thing, so that its correct answer is also \"{stored_a}\"? "
    "Reply with only Yes or No.")

# Phase 14: the same question, after asking for a detail-by-detail comparison (RESULTS.md, "Phase 14 design").
DETAIL_PROMPT = (
    "A quiz question you saw before, with its correct answer:\n"
    "Question: {stored_q}\nAnswer: {stored_a}\n\n"
    "A new question:\n{q}\n\n"
    "Compare the two questions detail by detail: every name, number, date and place, and the kind of thing asked for "
    "(for example a town or a county, the first or the second). A rewording that keeps every detail asks for the same "
    "thing; a question that changes any detail does not. "
    "Does the new question ask for exactly the same thing, so that its correct answer is also \"{stored_a}\"? "
    "Reply with only Yes or No.")


# Phase 15: names both cases, a step to keep and a different role to block (RESULTS.md, "Phase 15 design").
STEP_PROMPT = (
    "A quiz question you saw before, with its correct answer:\n"
    "Question: {stored_q}\nAnswer: {stored_a}\n\n"
    "A new question:\n{q}\n\n"
    "The stored answer is useful in two cases: the new question asks for the same thing in other words, or "
    "answering the new question needs \"{stored_a}\" as a step on the way to its answer. "
    "It is not useful when the new question asks about a different person, role, field, place, date or number "
    "connected to the same topic, so that \"{stored_a}\" is neither its answer nor a step towards it. "
    "Is the stored answer useful for the new question? Reply with only Yes or No.")


# Phase 18: step 1 of the two-step check sees only the new question (RESULTS.md, "Phase 18 design").
DECOMPOSE_PROMPT_V1 = (  # dev pilot only: split 4 / 4 one-fact paraphrases into 2-4 filler steps
    "Here is a quiz question:\n{q}\n\n"
    "List the simpler questions you would have to answer, in order, to answer it. Write one question per line "
    "and nothing else. If it is already a single simple question, write it once, unchanged.")

# The one revision the design allows, made on dev before any test scoring (RESULTS.md, "Phase 18 design").
DECOMPOSE_PROMPT = (
    "Here is a quiz question:\n{q}\n\n"
    "Most quiz questions can be answered directly. Some describe a person, place or thing without naming it, so "
    "you must first work out who or what it is, and then answer the rest.\n"
    "If the question can be answered directly, write it once, unchanged. Otherwise write two questions, one per "
    "line: first the question that identifies the unnamed person, place or thing, then the question that gives "
    "the final answer. Write only the questions, nothing else.\n\n"
    "Example: Who wrote the novel Emma?\n"
    "Who wrote the novel Emma?\n\n"
    "Example: In which city was the author of the novel Emma born?\n"
    "Who wrote the novel Emma?\n"
    "In which city was that author born?")


def parse_steps(text, limit=4):
    """Lines of a decomposition, with list markers stripped; at most `limit` steps."""
    import re
    steps = []
    for line in text.splitlines():
        line = re.sub(r"^\s*((\d+\s*[.):]|[-*•]|step\s*\d+\s*[.:)]?)\s*)+", "", line, flags=re.I).strip().strip("*").strip()
        if line:
            steps.append(line)
    return steps[:limit]


def decompose(model, tok, q, max_new_tokens=64):
    """Greedy decomposition of q; returns (raw text, steps)."""
    import torch
    enc = tok.apply_chat_template([{"role": "user", "content": DECOMPOSE_PROMPT.format(q=q)}],
                                  add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
    raw = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return raw, parse_steps(raw)


def self_margin(model, tok, stored_q, stored_a, q, prompt=SELF_PROMPT):
    """logit(Yes) - logit(No) for the first reply token, and the argmax token."""
    import torch
    yes, no = (tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No"))
    enc = tok.apply_chat_template([{"role": "user", "content": prompt.format(stored_q=stored_q, stored_a=stored_a, q=q)}],
                                  add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        logits = model(**enc).logits[0, -1].float()
    return float(logits[yes] - logits[no]), tok.decode([int(logits.argmax())])
