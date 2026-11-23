"""Phase 14: a number check for the fit gate. See RESULTS.md ("Phase 14 design").

Phase 13's self-check let through near-duplicates that differ from the stored question only in a number
(1666 vs 1667, 2005/6 vs 2006/7; finding 38). `numbers_conflict` flags a substitution: each question contains a
number the other one lacks. A number that is only added or only dropped is not a conflict, so paraphrases that
drop "in 2001" or spell "9" as "nine" pass.
"""

import re

_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty".split())}
_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
               "hundred": 100, "thousand": 1000, "million": 1000000, "billion": 1000000000})
_ORD = {w: i + 1 for i, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split())}
# decades written as words: "the sixties" -> 60
_DECADES = {"twenties": 20, "thirties": 30, "forties": 40, "fifties": 50, "sixties": 60, "seventies": 70,
            "eighties": 80, "nineties": 90}


def numbers(text):
    """The set of numbers in a question: digit runs ("2005/6" -> 2005, 6; "80s" -> 80; "no1" -> 1),
    number words, ordinals and decade words. A 4-digit year 19xx / 20xx also counts as its last two
    digits, so "80s" and "1980s" agree."""
    t = str(text).lower()
    out = set()
    for m in re.findall(r"\d+(?:,\d{3})*", t):
        n = int(m.replace(",", ""))
        out.add(n)
    for w in re.findall(r"[a-z]+", t):
        if w in _WORDS:
            out.add(_WORDS[w])
        elif w in _ORD:
            out.add(_ORD[w])
        elif w in _DECADES:
            out.add(_DECADES[w])
        elif w.endswith("th") and w[:-2] in _WORDS:  # "fifteenth" style ordinals not in _ORD
            out.add(_WORDS[w[:-2]])
    for n in list(out):
        if 1000 <= n <= 2099:
            out.add(n % 100)
    return out


def numbers_conflict(stored_q, q):
    """True if each question has a number the other lacks (a substituted number, not an added or dropped one)."""
    a, b = numbers(stored_q), numbers(q)
    return bool(a - b) and bool(b - a)
