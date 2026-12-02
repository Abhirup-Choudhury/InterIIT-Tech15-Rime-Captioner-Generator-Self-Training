"""Length regularisation (paper eq. 6), counted in words.

R_len = 1                      if n <= tau1
      = 1 - (n - tau1)/(tau2 - tau1)   if tau1 < n < tau2
      = 0                      otherwise

The paper counts tokens with tau1=2048, tau2=3072. Our captions are ~250 words and the competition scorer reads only
the first 300 words, so the unit here is words and the defaults sit around that cut.
"""
from __future__ import annotations

import re

_WORD = re.compile(r"\S+")


def count_words(text: str) -> int:
    return len(_WORD.findall(text or ""))


def truncate_words(text: str, max_words: int) -> str:
    """The first `max_words` words of `text`, whitespace preserved up to the cut."""
    if max_words is None or max_words <= 0:
        return text or ""
    end = None
    for i, m in enumerate(_WORD.finditer(text or ""), 1):
        if i == max_words:
            end = m.end()
            break
    return (text or "") if end is None else text[:end]


def length_reward(text: str, tau1: int = 280, tau2: int = 360) -> float:
    if tau2 <= tau1:
        raise ValueError("tau2 must be greater than tau1")
    n = count_words(text)
    if n <= tau1:
        return 1.0
    if n >= tau2:
        return 0.0
    return 1.0 - (n - tau1) / (tau2 - tau1)
