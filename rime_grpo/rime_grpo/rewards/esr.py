"""Evidence Sufficiency Reward (paper eq. 2-3).

For each cloze question the examiner returns one letter A-E, having seen only the caption. E = "Not given".
    r_k = r_pos  if the letter is the correct one
          r_abs  if the letter is E
          r_neg  otherwise (a wrong concrete claim; an unparseable answer is treated the same as E)
R_ESR = mean_k r_k
"""
from __future__ import annotations

from dataclasses import dataclass, field

R_POS, R_ABS, R_NEG = 1.0, -0.5, -1.0
LETTERS = ("A", "B", "C", "D", "E")


@dataclass
class ESRResult:
    reward: float
    n: int
    correct: int = 0
    abstained: int = 0
    wrong: int = 0
    invalid: int = 0
    per_question: dict = field(default_factory=dict)   # qid -> {"pred", "answer", "r"}


def normalise_letter(x) -> str | None:
    """'b', 'B)', ' (C) ', 'Option D' -> 'B', 'C', 'D'. None when no single letter A-E can be read."""
    if x is None:
        return None
    s = str(x).strip().upper()
    for junk in ("OPTION", "ANSWER", ":", "(", ")", ".", "[", "]"):
        s = s.replace(junk, " ")
    parts = s.split()
    if len(parts) >= 1 and parts[0] in LETTERS:
        return parts[0]
    return None


def esr_reward(questions: list[dict], predictions: dict, r_pos: float = R_POS, r_abs: float = R_ABS,
               r_neg: float = R_NEG) -> ESRResult:
    """`questions`: the clip's question-bank items (need "qid", "answer"). `predictions`: qid -> letter."""
    if not (r_neg < r_abs <= 0 < r_pos):
        raise ValueError("need r_neg < r_abs <= 0 < r_pos")
    res = ESRResult(reward=0.0, n=len(questions))
    if not questions:
        return res
    total = 0.0
    for q in questions:
        pred = normalise_letter(predictions.get(q["qid"]))
        if pred is None:                 # missing or malformed: the caption gave the examiner nothing usable
            r = r_abs
            res.invalid += 1
        elif pred == q["answer"]:
            r = r_pos
            res.correct += 1
        elif pred == "E":
            r = r_abs
            res.abstained += 1
        else:
            r = r_neg
            res.wrong += 1
        total += r
        res.per_question[q["qid"]] = {"pred": pred, "answer": q["answer"], "r": r}
    res.reward = total / len(questions)
    return res
