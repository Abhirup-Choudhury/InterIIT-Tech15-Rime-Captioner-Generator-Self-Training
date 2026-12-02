"""Deterministic rewrites of a description for the development set (the gold claims stay the original's).

  units   what the held-out "units" rewrites do, by rule: ms -> seconds (320 ms -> 0.32 seconds), "X-Y s" -> "from X to
          Y seconds", semitones -> st, Hz -> hertz, dB -> decibels, kHz -> kilohertz, syllables a second -> syllables
          per second. Values are unchanged; only their spelling and unit change.
These run on train_25k descriptions only. The held-out wording test is generator_parser_stress (LLM rewrites of
eval_500 descriptions), which the parser was not tuned on."""
import re


def units(d: str) -> str:
    t = re.sub(r"(\d+(?:\.\d+)?)\s*ms\b", lambda m: f"{float(m.group(1)) / 1000:g} seconds", d)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*[–-]\s*(\d+(?:\.\d+)?)\s*s\b", r"from \1 to \2 seconds", t)
    t = re.sub(r"(\d)\s*semitones?\b", r"\1 st", t)
    t = re.sub(r"(\d)\s*kHz\b", r"\1 kilohertz", t)
    t = re.sub(r"(\d)\s*Hz\b", r"\1 hertz", t)
    t = re.sub(r"(\d)\s*dB\b", r"\1 decibels", t)
    t = re.sub(r"syllables a second", "syllables per second", t)
    return t


VARIANTS = {"units": units}
