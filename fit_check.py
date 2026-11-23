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


def self_margin(model, tok, stored_q, stored_a, q, prompt=SELF_PROMPT):
    """logit(Yes) - logit(No) for the first reply token, and the argmax token."""
    import torch
    yes, no = (tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", "No"))
    enc = tok.apply_chat_template([{"role": "user", "content": prompt.format(stored_q=stored_q, stored_a=stored_a, q=q)}],
                                  add_generation_prompt=True, return_tensors="pt", return_dict=True).to(model.device)
    with torch.no_grad():
        logits = model(**enc).logits[0, -1].float()
    return float(logits[yes] - logits[no]), tok.decode([int(logits.argmax())])
